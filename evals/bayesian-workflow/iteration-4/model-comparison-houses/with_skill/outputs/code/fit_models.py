"""Fit both house-price models with the full workflow and save canonical artifacts.

For each model in <results>/<model_name>/:
  model_graph.png, prior_predictive.png, prior_predictive.json, inference_data.nc,
  trace.png, rank.png, forest.png, posterior_predictive.png, ppc_tstat_sd.png,
  summary.csv, psense.json, psense.png
(diagnostics.json / calibration.json / check_report.json come from the skill scripts,
run by run_all.sh.)

Usage:
    python fit_models.py --data ../house-prices-comparison/data/houses.csv \
                         --results ../house-prices-comparison [--models pooled hierarchical]
"""

import argparse
import json
import os
import time
import warnings

import arviz_plots as azp
import arviz_stats as azs
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pymc as pm  # noqa: E402

from models import BUILDERS, PARAMS, Standardizer  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)

RANDOM_SEED = sum(map(ord, "house-prices-comparison-v1"))
CHAINS = 4
DRAWS = 1000
TUNE = 1000


def save_pc(pc, path):
    pc.savefig(path)
    plt.close("all")


def fit_one(name, df, results_dir, seed):
    rng = np.random.default_rng(seed)
    out = os.path.join(results_dir, name)
    os.makedirs(out, exist_ok=True)
    std = Standardizer(df)
    neighborhoods = sorted(df["neighborhood"].unique())
    model = BUILDERS[name](df, std, neighborhoods)

    # --- Model graph ---
    pm.model_to_graphviz(model).render(
        os.path.join(out, "model_graph"), format="png", cleanup=True
    )

    # --- Prior predictive check (inspect BEFORE fitting) ---
    with model:
        prior = pm.sample_prior_predictive(draws=500, random_seed=rng)
    save_pc(
        azp.plot_ppc_dist(prior, group="prior_predictive"),
        os.path.join(out, "prior_predictive.png"),
    )
    pp_price = np.exp(prior["prior_predictive"]["log_price"].values.ravel())
    q = np.quantile(pp_price, [0.01, 0.05, 0.5, 0.95, 0.99])
    prior_report = {
        "price_quantiles_usd": dict(zip(["q01", "q05", "q50", "q95", "q99"], q.round(-3).tolist())),
        "share_below_50k": float(np.mean(pp_price < 50_000)),
        "share_above_5M": float(np.mean(pp_price > 5_000_000)),
        "observed_price_range_usd": [float(df["price"].min()), float(df["price"].max())],
    }
    with open(os.path.join(out, "prior_predictive.json"), "w") as f:
        json.dump(prior_report, f, indent=2)
    print(f"[{name}] prior predictive price quantiles: {prior_report['price_quantiles_usd']}")

    # --- Inference: nutpie + low-rank mass matrix, 4 chains ---
    t0 = time.time()
    with model:
        idata = pm.sample(
            draws=DRAWS,
            tune=TUNE,
            chains=CHAINS,
            nuts_sampler="nutpie",
            nuts_sampler_kwargs={"low_rank_modified_mass_matrix": True},
            random_seed=rng,
            progressbar=False,
        )
    print(f"[{name}] sampled in {time.time() - t0:.1f}s")
    nc_path = os.path.join(out, "inference_data.nc")
    idata.to_netcdf(nc_path)  # save immediately after sampling

    # --- Posterior predictive, log-likelihood (LOO), log-prior (psense) ---
    with model:
        pm.sample_posterior_predictive(idata, extend_inferencedata=True, random_seed=rng)
        pm.compute_log_likelihood(idata, model=model)
        pm.stats.compute_log_prior(idata, model=model)
    for group in ("prior", "prior_predictive"):
        idata[group] = prior[group]
    idata.to_netcdf(nc_path)

    params = PARAMS[name]

    # --- Convergence visuals ---
    save_pc(azp.plot_trace(idata, var_names=params), os.path.join(out, "trace.png"))
    save_pc(azp.plot_rank(idata, var_names=params), os.path.join(out, "rank.png"))

    # --- Posterior summaries ---
    save_pc(
        azp.plot_forest(idata, var_names=[p for p in params if p != "intercept"], combined=True),
        os.path.join(out, "forest.png"),
    )
    summary = azs.summary(idata, var_names=params + (["nbhd_effect"] if name == "hierarchical" else []))
    summary.to_csv(os.path.join(out, "summary.csv"))

    # --- Posterior predictive checks ---
    save_pc(azp.plot_ppc_dist(idata), os.path.join(out, "posterior_predictive.png"))
    save_pc(azp.plot_ppc_tstat(idata, t_stat="std"), os.path.join(out, "ppc_tstat_sd.png"))
    # Targeted, GROUPED PPC: the marginal PPC/PIT cannot see a missing grouping
    # structure, so check the spread of neighborhood mean log-prices directly.
    codes = pd.Categorical(df["neighborhood"], categories=neighborhoods).codes
    counts = np.bincount(codes, minlength=len(neighborhoods))

    def sd_neighborhood_means(x):
        return np.std(np.bincount(codes, weights=x, minlength=len(neighborhoods)) / counts)

    save_pc(
        azp.plot_ppc_tstat(idata, t_stat=sd_neighborhood_means),
        os.path.join(out, "ppc_tstat_nbhd_sd.png"),
    )
    yrep = idata["posterior_predictive"]["log_price"].stack(s=("chain", "draw")).transpose("s", "obs").values
    t_rep = np.array([sd_neighborhood_means(r) for r in yrep])
    t_obs = sd_neighborhood_means(np.log(df["price"].to_numpy()))
    with open(os.path.join(out, "ppc_grouped.json"), "w") as f:
        json.dump({
            "statistic": "SD across neighborhoods of mean log-price",
            "observed": float(t_obs),
            "replicated_mean": float(t_rep.mean()),
            "replicated_eti89": np.quantile(t_rep, [0.055, 0.945]).tolist(),
            "p_value_T_rep_ge_T_obs": float(np.mean(t_rep >= t_obs)),
        }, f, indent=2)

    # --- Prior sensitivity ---
    # Power-scale only the top-level priors (skill: "power-scale only the top-level
    # hyperpriors"). In the non-centered hierarchical model the N(0, 1) on nbhd_z is
    # the *population distribution* (model structure), not a prior choice; scaling it
    # rescales the neighborhood effects and trades off 1:1 with sigma_nbhd, which
    # produces a spurious "strong prior" flag. The all-terms run is kept for audit.
    ps = azs.psense_summary(idata, var_names=params, prior_var_names=params)
    with open(os.path.join(out, "psense.json"), "w") as f:
        f.write(ps.to_json(orient="index"))
    ps_all = azs.psense_summary(idata, var_names=params)
    with open(os.path.join(out, "psense_all_prior_terms.json"), "w") as f:
        f.write(ps_all.to_json(orient="index"))
    save_pc(
        azp.plot_psense_dist(idata, var_names=params, prior_var_names=params),
        os.path.join(out, "psense.png"),
    )
    print(f"[{name}] psense (top-level priors):\n{ps}\n[{name}] psense (all prior terms):\n{ps_all}")
    return idata


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--results", required=True)
    parser.add_argument("--models", nargs="+", default=["pooled", "hierarchical"])
    args = parser.parse_args()
    df = pd.read_csv(args.data)
    for i, name in enumerate(args.models):
        fit_one(name, df, args.results, RANDOM_SEED + i)


if __name__ == "__main__":
    main()
