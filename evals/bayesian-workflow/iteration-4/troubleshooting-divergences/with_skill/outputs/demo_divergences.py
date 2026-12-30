"""Divergences + R-hat 1.03 + "one chain stuck": a reproducible SYNTHETIC demo.

All data here are simulated (eight-schools-style: 8 groups, noisy group
estimates with known standard errors, small true between-group SD). Nothing
comes from the user's model -- it illustrates the triage and fix workflow.

Steps
  1. Simulate data; build the "broken" model (centered hierarchy, HalfCauchy scale)
  2. Prior predictive check
  3. Multi-seed sweep of fixes (so no conclusion rests on one lucky seed),
     compared with a long non-centered reference run for bias in tau
  4. Two illustrative centered fits picked from the sweep by stated rules
     (pm.sample + nutpie low-rank, 4 x 1000 draws), saved for the skill's
     diagnose_model.py / check_diagnostics.py, plus per-chain triage + plots
  5. Fixed (non-centered) fit with the same seed, same scripts + PPC
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import arviz as az
import arviz_plots as azp
import arviz_stats as azs
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pymc as pm  # noqa: E402

from triage import divergence_location, divergence_tail_share, per_chain_table  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

OUT = Path(__file__).parent
FIG = OUT / "figures"
RES = OUT / "results"
FIG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)

from demo_model import (  # noqa: E402
    RANDOM_SEED, centered_model, noncentered_model, sigma, summarise, theta_true, y,
)

rng = np.random.default_rng(RANDOM_SEED)

# ---------------------------------------------------------------- 2. prior predictive
with centered_model():
    prior = pm.sample_prior_predictive(draws=1000, random_seed=rng)
prior_y = prior["prior_predictive"]["y"].values.ravel()
prior_q = np.quantile(prior_y, [0.05, 0.5, 0.95])
print(f"Prior predictive y, 5/50/95%: {prior_q.round(1)} (observed range {y.min():.1f}..{y.max():.1f})")

# ---------------------------------------------------------------- 3. sweep
# pm.sample everywhere, so a seed means the same thing in the sweep and in the
# illustrative fit below (pm.sample derives per-chain seeds from random_seed).
MODELS = {"centered": centered_model(), "noncentered": noncentered_model()}


def run(param, target_accept, seed, adaptation="low_rank", draws=1000, chains=4):
    # fresh dict each call: pm.sample writes target_accept into this dict
    nuts_kwargs = {"low_rank_modified_mass_matrix": True} if adaptation == "low_rank" else None
    with MODELS[param]:
        return pm.sample(
            nuts_sampler="nutpie", nuts_sampler_kwargs=nuts_kwargs, target_accept=target_accept,
            chains=chains, draws=draws, tune=1000, random_seed=seed, progressbar=False,
        )


# Reference posterior for tau: long non-centered run (4 x 10,000 draws).
t0 = time.time()
ref = run("noncentered", 0.95, seed=RANDOM_SEED, draws=10_000)
ref_s = summarise(ref)
print(f"Reference (NC, 4x10000, ta=0.95): {ref_s}  [{time.time() - t0:.1f}s]")

CONFIGS = [
    ("centered", 0.80, "low_rank"),
    ("centered", 0.80, "diag"),
    ("centered", 0.95, "low_rank"),
    ("centered", 0.99, "low_rank"),
    ("noncentered", 0.80, "low_rank"),
    ("noncentered", 0.95, "low_rank"),
]
SEEDS = [RANDOM_SEED + k for k in range(10)]
rows = []
for param, ta, adapt in CONFIGS:
    for s in SEEDS:
        r = summarise(run(param, ta, s, adaptation=adapt))
        rows.append({"parameterization": param, "target_accept": ta, "adaptation": adapt, "seed": s, **r})
sweep = pd.DataFrame(rows)
sweep.to_csv(RES / "sweep_per_seed.csv", index=False)

g = sweep.groupby(["parameterization", "target_accept", "adaptation"], sort=False)
table = pd.DataFrame({
    "div median": g["divergences"].median(),
    "div min-max": g["divergences"].agg(lambda x: f"{x.min()}-{x.max()}"),
    "fits with 0 div": g["divergences"].agg(lambda x: f"{(x == 0).sum()}/{len(x)}"),
    "fits R-hat>1.01": g["rhat_max"].agg(lambda x: f"{(x > 1.01).sum()}/{len(x)}"),
    "worst R-hat": g["rhat_max"].max().round(3),
    "min ESS_bulk tau": g["ess_bulk_tau"].min().round(0),
    "min ESS_tail tau": g["ess_tail_tau"].min().round(0),
    "P(tau<1) mean [min,max]": g["p_tau_lt_1"].agg(
        lambda x: f"{x.mean():.3f} [{x.min():.3f}, {x.max():.3f}]"),
})
table.to_csv(RES / "sweep_summary.csv")
with pd.option_context("display.width", 250, "display.max_columns", 20):
    print(table)
print(f"Reference P(tau<1) = {ref_s['p_tau_lt_1']:.3f}, tau q05 = {ref_s['tau_q05']:.3f}")

# ---------------------------------------------------------------- 4. illustrative centered fits
# Two centered/0.80/low-rank fits from the sweep, picked by stated rules:
#  "frozen": R-hat > 1.01 and total divergences closest to the user's 47
#  "mild":   max R-hat closest to the user's 1.03
base = sweep.query("parameterization == 'centered' and target_accept == 0.8 and adaptation == 'low_rank'")
cand = base[(base["rhat_max"] > 1.01) & (base["divergences"] > 0)]
cand = cand if len(cand) else base
seed_frozen = int(cand.iloc[(cand["divergences"] - 47).abs().argsort()]["seed"].iloc[0])
seed_mild = int(base.iloc[(base["rhat_max"] - 1.03).abs().argsort()]["seed"].iloc[0])
print(f"Illustrative seeds: frozen={seed_frozen}, mild={seed_mild}")

TRIAGE_VARS = ["mu", "tau", "log_tau"]


def illustrate(tag, param, seed, target_accept=0.80):
    model = MODELS[param]
    idata = run(param, target_accept, seed)
    with model:
        pm.compute_log_likelihood(idata, model=model)
        pm.sample_posterior_predictive(idata, extend_inferencedata=True, random_seed=rng)
    idata.to_netcdf(RES / f"{tag}_inference_data.nc")  # save before any post-processing

    idata["posterior"]["log_tau"] = np.log(idata["posterior"]["tau"])
    tab = per_chain_table(idata, TRIAGE_VARS)
    loc = divergence_location(idata, ["mu", "tau"])
    tab.round(4).to_csv(RES / f"{tag}_per_chain.csv")
    share = divergence_tail_share(idata, ["mu", "tau"])
    json.dump({"mean_percentile": loc, "tail_share_10pct": share},
              open(RES / f"{tag}_divergence_location.json", "w"), indent=2)
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(f"\n[{tag}] seed {seed} per-chain triage:\n", tab.round(3))
    print(f"[{tag}] divergence location (mean pooled percentile):", {k: round(v, 3) for k, v in loc.items()})
    print(f"[{tag}] divergence tail share (bottom/top 10%):",
          {k: (round(d["low"], 2), round(d["high"], 2), d["n_divergent"], d["n_distinct"]) for k, d in share.items()})
    summ = azs.summary(idata, var_names=["mu", "tau"])
    summ.to_csv(RES / f"{tag}_summary.csv")
    print(f"[{tag}] summary (89% ETI):\n", summ)
    tau = idata["posterior"]["tau"].values.ravel()
    print(f"[{tag}] P(tau<1) = {(tau < 1).mean():.3f} (reference {ref_s['p_tau_lt_1']:.3f})")

    # Plots: ArviZ for everything; always pass var_names
    azp.plot_trace_dist(idata, var_names=["mu", "log_tau"]).savefig(FIG / f"{tag}_trace.png")
    azp.plot_rank(idata, var_names=["mu", "log_tau"]).savefig(FIG / f"{tag}_rank.png")
    theta_name = "theta" if param == "centered" else "theta_raw"
    azp.plot_pair(idata, var_names=["log_tau", "mu", theta_name], coords={"group": [0]},
                  visuals={"divergence": True}).savefig(FIG / f"{tag}_pair_divergences.png")
    if param == "noncentered":
        azp.plot_ppc_dist(idata).savefig(FIG / f"{tag}_ppc.png")
    plt.close("all")
    return idata


idata_frozen = illustrate("centered_frozen", "centered", seed_frozen)
idata_mild = illustrate("centered_mild", "centered", seed_mild)

# ---------------------------------------------------------------- 5. fixed fit
# Same seed as the frozen fit, default target_accept: only the parameterization changed.
idata_nc = illustrate("noncentered", "noncentered", seed_frozen)
# Final recommended configuration: non-centered + target_accept 0.95 (clears the
# last stray divergence; 10/10 sweep fits had zero divergences at this setting).
idata_final = illustrate("noncentered_ta095", "noncentered", seed_frozen, target_accept=0.95)

json.dump({"reference": ref_s, "seed_frozen": seed_frozen, "seed_mild": seed_mild,
           "prior_pred_q05_50_95": prior_q.tolist(),
           "y": y.tolist(), "sigma": sigma.tolist(), "theta_true": theta_true.tolist()},
          open(RES / "demo_meta.json", "w"), indent=2)
