"""Demo-specific comparison analysis on top of compare_models.run_comparison.

1. PSIS-LOO for both models; observations with Pareto k > good_k get an EXACT refit
   (azs.reloo with wrappers.HousePriceWrapper). Moment matching
   (azs.loo(..., moment_match=True, model=model)) is also reported for transparency.
2. Generic comparison (compare_models.run_comparison) on the corrected LOO objects.
3. What the choice changes in practice: coefficients vs the known simulation truth,
   neighborhood shrinkage, and predicted prices for concrete example houses.

Usage:
    python analyze_comparison.py --data ../house-prices-comparison/data/houses.csv \
        --results ../house-prices-comparison
"""

import argparse
import json
import os
import warnings

import arviz as az
import arviz_plots as azp
import arviz_stats as azs
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pymc as pm  # noqa: E402
from scipy.special import logsumexp  # noqa: E402

from compare_models import run_comparison  # noqa: E402
from cv_utils import pooled_loglik  # noqa: E402
from models import BUILDERS, Standardizer  # noqa: E402
from wrappers import HousePriceWrapper  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

RANDOM_SEED = sum(map(ord, "house-prices-comparison-analysis-v1"))
CI = 0.89  # ArviZ default ETI; no domain reason to change it here


def flat(da):
    return np.asarray(da.stack(sample=("chain", "draw")).transpose("sample", ...).values)


def prior_effect_mc_check(wrapper, i):
    """Independent cross-check of the 'unseen neighborhood' marginal: refit without
    obs i and score it with the refit's own (prior-only) draws of that neighborhood's
    effect, i.e. Monte Carlo integration instead of the analytic marginal."""
    train, test = wrapper.sel_observations(i)
    idata_i = wrapper.get_inference_data(wrapper.sample(train))
    p = idata_i["posterior"]
    y = np.log(test["price"].to_numpy())
    mu = (flat(p["intercept"])[:, None]
          + flat(p["beta_sqft"])[:, None] * wrapper.std(test, "sqft")[None, :]
          + flat(p["beta_bed"])[:, None] * wrapper.std(test, "bedrooms")[None, :])
    eff = flat(p["nbhd_effect"].sel(neighborhood=test["neighborhood"].iloc[0]))
    ll_mc = pooled_loglik(y, mu + eff[:, None], flat(p["sigma"]))[:, 0]
    ll_an = np.asarray(wrapper.log_likelihood__i(test, idata_i).values).ravel()
    lme = lambda a: float(logsumexp(a) - np.log(a.size))  # noqa: E731
    return {"elpd_i_analytic_marginal": lme(ll_an), "elpd_i_mc_prior_effect": lme(ll_mc),
            "refit_convergence": wrapper.fit_log[-1],
            "neighborhood_has_other_sales": bool((train["neighborhood"] == test["neighborhood"].iloc[0]).any())}


def predict_examples(df, std, nbhds, idatas, rng, truth):
    """Predicted price for a 2,000 sq ft / 3-bed house in a big, a tiny and a new neighborhood."""
    sizes = df["neighborhood"].value_counts()
    big, tiny = sizes.index[0], sizes[sizes == 2].index[0]
    houses = pd.DataFrame({"neighborhood": [big, tiny], "sqft": [2000, 2000], "bedrooms": [3, 3], "price": [1.0, 1.0]})
    rows = []
    for name, dt in idatas.items():
        model = BUILDERS[name](df, std, nbhds)
        new_data = {"x_sqft": std(houses, "sqft"), "x_bed": std(houses, "bedrooms")}
        if name == "hierarchical":
            new_data["nbhd_idx"] = pd.Categorical(houses["neighborhood"], categories=nbhds).codes
        with model:
            pm.set_data(new_data, coords={"obs": np.arange(len(houses))})
            pred = pm.sample_posterior_predictive(dt, predictions=True, random_seed=rng, progressbar=False)
        lp = pred["predictions"]["log_price"]
        for j, nb in enumerate(houses["neighborhood"]):
            draws = np.exp(flat(lp.isel(obs=j)))
            rows.append({"model": name, "where": f"{nb} ({sizes[nb]} sales)", **_q(draws)})
        # brand-new neighborhood: pooled = same as anywhere; hierarchical = draw a new effect
        if name == "pooled":
            draws = np.exp(flat(lp.isel(obs=0)))
        else:
            with pm.Model() as new_nbhd:
                intercept = pm.Flat("intercept")
                beta_sqft = pm.Flat("beta_sqft")
                beta_bed = pm.Flat("beta_bed")
                sigma = pm.HalfFlat("sigma")
                sigma_nbhd = pm.HalfFlat("sigma_nbhd")
                z_new = pm.Normal("nbhd_z_new", 0.0, 1.0)  # not in the trace -> drawn fresh
                mu = intercept + beta_sqft * std(houses.iloc[[0]], "sqft")[0] + beta_bed * std(houses.iloc[[0]], "bedrooms")[0]
                pm.Normal("log_price_new", mu + z_new * sigma_nbhd, sigma)
                pred_new = pm.sample_posterior_predictive(
                    dt, var_names=["log_price_new"], predictions=True, random_seed=rng, progressbar=False
                )
            draws = np.exp(flat(pred_new["predictions"]["log_price_new"]))
        rows.append({"model": name, "where": "new neighborhood (0 sales)", **_q(draws)})

    # True expected (median) price for reference, from the simulation truth
    def true_median(nb_eff):
        return float(np.exp(truth["intercept_log_price_at_1800sqft_3bed"] + truth["beta_per_1000_sqft"] * 0.2 + nb_eff))
    ref = {
        f"{big} ({sizes[big]} sales)": true_median(truth["neighborhood_effects"][big]),
        f"{tiny} ({sizes[tiny]} sales)": true_median(truth["neighborhood_effects"][tiny]),
        "new neighborhood (0 sales)": true_median(0.0),
    }
    out = pd.DataFrame(rows)
    out["true_median_price"] = out["where"].map(ref).round(-3)
    return out


def _q(draws):
    lo, med, hi = np.quantile(draws, [(1 - CI) / 2, 0.5, 1 - (1 - CI) / 2])
    return {"median": round(med, -3), "eti89_low": round(lo, -3), "eti89_high": round(hi, -3),
            "eti89_width_pct_of_median": round(100 * (hi - lo) / med, 1)}


def coefficient_table(idatas, std, truth):
    true_per_sd = {
        "beta_sqft": truth["beta_per_1000_sqft"] * std.sd["sqft"] / 1000,
        "beta_bed": truth["beta_per_bedroom"] * std.sd["bedrooms"],
        "sigma": truth["sigma_residual"],
        "sigma_nbhd": truth["sigma_neighborhood"],
    }
    # The pooled model's sigma is a TOTAL SD (residual + location spread). Its truth is
    # sqrt(sigma_res^2 + var(u)), with var(u) of the effects realized in this sample
    # (house-weighted, since sigma is a per-house SD); nominal population value in notes.
    u = pd.Series(truth["neighborhood_effects"])
    n_j = pd.Series(truth["neighborhood_sizes"])[u.index]
    var_u_houses = float(np.average((u - np.average(u, weights=n_j)) ** 2, weights=n_j))
    pooled_sigma_truth = float(np.sqrt(truth["sigma_residual"] ** 2 + var_u_houses))
    rows = []
    for name, dt in idatas.items():
        s = azs.summary(dt, var_names=[v for v in true_per_sd if v in dt["posterior"]], ci_prob=CI, kind="stats")
        for v, r in s.iterrows():
            t = pooled_sigma_truth if (name == "pooled" and v == "sigma") else true_per_sd[v]
            note = ("total SD: sqrt(0.15^2 + realized house-weighted var of nbhd effects); "
                    f"nominal population value {np.hypot(truth['sigma_residual'], truth['sigma_neighborhood']):.3f}"
                    if (name == "pooled" and v == "sigma") else "")
            rows.append({"model": name, "param": v, "mean": r["mean"], "sd": r["sd"],
                         "eti89_low": r.iloc[2], "eti89_high": r.iloc[3], "truth": t, "note": note})
    return pd.DataFrame(rows)


def shrinkage_plot(df, dt_h, truth, path):
    eff = dt_h["posterior"]["nbhd_effect"]
    mean = eff.mean(("chain", "draw")).to_series()
    lo = eff.quantile((1 - CI) / 2, ("chain", "draw")).to_series()
    hi = eff.quantile(1 - (1 - CI) / 2, ("chain", "draw")).to_series()
    true = pd.Series(truth["neighborhood_effects"])
    n = df["neighborhood"].value_counts().reindex(mean.index)
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.errorbar(true[mean.index], mean, yerr=[mean - lo, hi - mean], fmt="none", ecolor="0.7", lw=1, zorder=1)
    sc = ax.scatter(true[mean.index], mean, c=np.log(n), s=20 + 3 * n, cmap="viridis", zorder=2)
    lim = [min(true.min(), lo.min()) - 0.05, max(true.max(), hi.max()) + 0.05]
    ax.plot(lim, lim, "k--", lw=1, label="perfect recovery")
    ax.axhline(0, color="0.5", lw=0.8, ls=":", label="complete pooling (pooled model)")
    cb = fig.colorbar(sc, ax=ax)
    cb.set_label("log(# sales in neighborhood)")
    ax.set_xlabel("true neighborhood effect (log-price)")
    ax.set_ylabel("posterior mean effect, 89% ETI")
    ax.set_title("Hierarchical model: small neighborhoods shrink toward 0")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--results", required=True)
    args = parser.parse_args()
    rng = np.random.default_rng(RANDOM_SEED)
    out = os.path.join(args.results, "comparison")
    os.makedirs(out, exist_ok=True)

    df = pd.read_csv(args.data)
    with open(os.path.join(os.path.dirname(args.data), "truth.json")) as f:
        truth = json.load(f)
    std = Standardizer(df)
    nbhds = sorted(df["neighborhood"].unique())
    idatas = {m: az.from_netcdf(os.path.join(args.results, m, "inference_data.nc")) for m in BUILDERS}

    # --- 1. LOO with Pareto-k remediation ---
    loos, remediation, k_orig = {}, {}, {}
    for name, dt in idatas.items():
        loo = azs.loo(dt, pointwise=True)
        bad = np.where(np.asarray(loo.pareto_k.values) > loo.good_k)[0]
        entry = {"psis_elpd": float(loo.elpd), "flagged_obs": bad.tolist()}
        k_orig[name] = np.asarray(loo.pareto_k.values, dtype=float).copy()
        if bad.size:
            # (a) moment matching (cheap, no refit) — reported for transparency
            loo_mm = azs.loo(dt, pointwise=True, moment_match=True, model=BUILDERS[name](df, std, nbhds))
            # (b) exact refit for every flagged house (azs.reloo) — used for the comparison
            wrapper = HousePriceWrapper(name, df, dt, seed=RANDOM_SEED + 1)
            loo_re = azs.reloo(wrapper, loo_orig=loo, pointwise=True)
            entry.update({
                "moment_matched_elpd": float(loo_mm.elpd),
                "max_k_after_mm": float(np.nanmax(loo_mm.pareto_k.values)),
                "reloo_elpd": float(loo_re.elpd), "reloo_se": float(loo_re.se),
                "reloo_refit_convergence": wrapper.fit_log,
                "per_obs": [],
            })
            for i in bad:
                entry["per_obs"].append({
                    "obs": int(i), "neighborhood": df.loc[i, "neighborhood"],
                    "k_psis": float(loo.pareto_k.values[i]), "k_after_mm": float(loo_mm.pareto_k.values[i]),
                    "elpd_i_psis": float(loo.elpd_i.values[i]), "elpd_i_mm": float(loo_mm.elpd_i.values[i]),
                    "elpd_i_exact_reloo": float(loo_re.elpd_i.values[i]),
                    **prior_effect_mc_check(HousePriceWrapper(name, df, dt, seed=RANDOM_SEED + 2), int(i)),
                })
            loo = loo_re
        loos[name] = loo
        remediation[name] = entry
    with open(os.path.join(out, "loo_remediation.json"), "w") as f:
        json.dump(remediation, f, indent=2)
    print(json.dumps(remediation, indent=2))

    # --- 2. Generic comparison on the corrected LOO objects ---
    res = run_comparison(idatas, out, loos=loos, groups=df["neighborhood"].to_numpy(),
                         k_before_correction=k_orig)
    print(pd.DataFrame(res["compare"]).to_string())
    print(json.dumps({k: res[k] for k in ("predictive_metrics", "crps_difference", "pointwise")}, indent=2, default=float))

    # --- 3. What the choice changes ---
    coefs = coefficient_table(idatas, std, truth)
    coefs.to_csv(os.path.join(out, "coefficients_vs_truth.csv"), index=False)
    print(coefs.round(3).to_string())
    pc = azp.plot_forest(
        {m: idatas[m] for m in idatas}, var_names=["beta_sqft", "beta_bed", "sigma"], combined=True
    )
    pc.add_legend("model")
    pc.savefig(os.path.join(out, "forest_shared_params.png"))
    plt.close("all")
    shrinkage_plot(df, idatas["hierarchical"], truth, os.path.join(out, "shrinkage.png"))
    preds = predict_examples(df, std, nbhds, idatas, rng, truth)
    preds.to_csv(os.path.join(out, "example_predictions.csv"), index=False)
    print(preds.to_string())


if __name__ == "__main__":
    main()
