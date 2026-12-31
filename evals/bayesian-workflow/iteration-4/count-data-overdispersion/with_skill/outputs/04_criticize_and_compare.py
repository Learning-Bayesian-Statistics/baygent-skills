"""Step 3: model criticism (PPC, targeted t-stats, residuals) and LOO comparison.

Run after 03_fit_models.py and the skill's diagnose_model.py / calibration_check.py.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import arviz as az  # noqa: E402
import arviz_plots as azp  # noqa: E402
import arviz_stats as azs  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xarray as xr  # noqa: E402
from scipy import stats  # noqa: E402

import tickets as tk  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "support-tickets-negbin"
SEED = sum(map(ord, "support-tickets-criticism"))
PARAMS = {
    "poisson": ["intercept", "dow_effect", "beta_release"],
    "negbin": ["intercept", "dow_effect", "beta_release", "overdispersion"],
    "negbin_ext": ["intercept", "dow_effect", "beta_release", "beta_post_release",
                   "beta_trend", "overdispersion"],
}

df = tk.add_features(pd.read_csv(HERE / "data" / "tickets.csv", parse_dates=["date"]))
idatas = {k: az.from_netcdf(RESULTS / k / "inference_data.nc") for k in tk.MODEL_KINDS}


def save(pc_or_none, path):
    plt.gcf().savefig(path, dpi=110, bbox_inches="tight")
    plt.close("all")


# --------------------------------------------------------------- test statistics for counts
def n_ge(k):
    return lambda y: (np.asarray(y) >= k).sum(axis=-1)


TSTATS = {
    "mean": lambda y: np.asarray(y).mean(axis=-1),
    "var_to_mean": lambda y: np.asarray(y).var(axis=-1) / np.asarray(y).mean(axis=-1),
    "max": lambda y: np.asarray(y).max(axis=-1),
    "n_days_ge_30": n_ge(30),
    "n_days_ge_40": n_ge(40),
    "n_zero_days": lambda y: (np.asarray(y) == 0).sum(axis=-1),
    "weekend_mean": lambda y: np.asarray(y)[..., df["dow_idx"].to_numpy() >= 5].mean(axis=-1),
}


def ppc_tstats(idata):
    pp = idata.posterior_predictive["tickets"].transpose("chain", "draw", "day").values
    pp = pp.reshape(-1, pp.shape[-1])
    yobs = idata.observed_data["tickets"].values
    out = {}
    for name, f in TSTATS.items():
        t_rep, t_obs = f(pp), float(f(yobs))
        out[name] = {
            "observed": round(t_obs, 3),
            "replicated_89_eti": [round(float(q), 3) for q in np.quantile(t_rep, [0.055, 0.945])],
            # Posterior predictive p-value with mid-p for ties (discrete statistics).
            "p_rep_ge_obs": round(float((t_rep > t_obs).mean() + 0.5 * (t_rep == t_obs).mean()), 3),
        }
    return out


# --------------------------------------------------------------- randomized quantile residuals
def quantile_residuals(idata, seed):
    """Dunn-Smyth residuals from LOO-PIT: Phi^-1(PIT). N(0, 1) under a correct model."""
    pit = azs.loo_pit(idata, var_names=["tickets"], random_state=seed)["tickets"]
    s = idata.posterior.sizes["chain"] * idata.posterior.sizes["draw"]
    v = np.random.default_rng(seed).uniform(size=pit.shape)
    pit = (s * pit.values + v) / (s + 1)  # keep strictly inside (0, 1), as calibration_check.py
    return pit, stats.norm.ppf(pit)


def mean_se(x):
    x = np.asarray(x, dtype=float)
    return {"n": int(x.size), "mean": round(float(x.mean()), 3),
            "se": round(float(x.std(ddof=1) / np.sqrt(x.size)), 3)}


criticism = {}
for kind, idata in idatas.items():
    out = RESULTS / kind
    params = PARAMS[kind]

    summary = azs.summary(idata, var_names=params)  # 89% ETI by default
    summary.to_csv(out / "summary.csv")

    azp.plot_trace(idata, var_names=params)
    save(None, out / "trace.png")
    azp.plot_rank(idata, var_names=params)
    save(None, out / "rank.png")
    azp.plot_forest(idata, var_names=params, combined=True)
    save(None, out / "forest.png")
    azp.plot_ppc_dist(idata, kind="ecdf", num_samples=100)
    save(None, out / "posterior_predictive.png")
    azp.plot_ppc_rootogram(idata)
    save(None, out / "ppc_rootogram.png")
    for t_name, t_stat in (("max", "max"), ("var", "var")):
        azp.plot_ppc_tstat(idata, t_stat=t_stat)
        save(None, out / f"ppc_tstat_{t_name}.png")

    pit, resid = quantile_residuals(idata, SEED)
    rdf = df[["date", "day_of_week", "release", "post_release", "time_std", "tickets"]].copy()
    rdf["loo_pit"] = pit
    rdf["quantile_residual"] = resid
    rdf["mu_mean"] = idata.posterior["mu"].mean(("chain", "draw")).values
    loo = azs.loo(idata, pointwise=True)
    rdf["pareto_k"] = np.asarray(loo.pareto_k)
    rdf.to_csv(out / "residuals.csv", index=False)

    rho, rho_p = stats.spearmanr(rdf["time_std"], rdf["quantile_residual"])
    slope = np.polyfit(rdf["time_std"], rdf["quantile_residual"], 1)[0]
    criticism[kind] = {
        "ppc_tstats": ppc_tstats(idata),
        "residuals": {
            "post_release_days": mean_se(rdf.loc[rdf["post_release"] == 1, "quantile_residual"]),
            "other_non_release_days": mean_se(
                rdf.loc[(rdf["post_release"] == 0) & (rdf["release"] == 0), "quantile_residual"]),
            "release_days": mean_se(rdf.loc[rdf["release"] == 1, "quantile_residual"]),
            "time_spearman_rho": round(float(rho), 3),
            "time_spearman_p": round(float(rho_p), 4),
            "time_ols_slope_per_sd": round(float(slope), 3),
            # Serial dependence: approx. 2-SE band under independence is +/- 2/sqrt(n).
            "acf_lag1": round(float(rdf["quantile_residual"].autocorr(1)), 3),
            "acf_lag7": round(float(rdf["quantile_residual"].autocorr(7)), 3),
            "acf_2se_band": round(2 / np.sqrt(len(rdf)), 3),
            "first_half_mean": mean_se(rdf.loc[rdf["time_std"] < 0, "quantile_residual"]),
            "second_half_mean": mean_se(rdf.loc[rdf["time_std"] >= 0, "quantile_residual"]),
        },
        "days_loo_pit_gt_0.99": rdf.loc[rdf["loo_pit"] > 0.99,
                                        ["date", "day_of_week", "release", "post_release",
                                         "tickets", "mu_mean", "loo_pit", "pareto_k"]]
        .assign(date=lambda d: d["date"].dt.strftime("%Y-%m-%d"),
                mu_mean=lambda d: d["mu_mean"].round(1), loo_pit=lambda d: d["loo_pit"].round(4),
                pareto_k=lambda d: d["pareto_k"].round(3))
        .to_dict(orient="records"),
    }

    # Residual plots (no ArviZ equivalent for residual-vs-covariate scatter).
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6), gridspec_kw={"width_ratios": [3, 1.2]})
    ax = axes[0]
    ax.scatter(rdf["date"], rdf["quantile_residual"], s=12, color="0.35")
    ax.plot(rdf["date"], rdf["quantile_residual"].rolling(21, center=True, min_periods=7).mean(),
            color="C0", lw=2, label="21-day rolling mean")
    ax.scatter(rdf.loc[rdf["post_release"] == 1, "date"],
               rdf.loc[rdf["post_release"] == 1, "quantile_residual"],
               s=30, color="C3", label="day after a release", zorder=3)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylabel("randomized quantile residual")
    ax.set_title(f"{kind}: LOO quantile residuals over time")
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    ax = axes[1]
    groups = {
        "release": rdf["release"] == 1,
        "day after\nrelease": rdf["post_release"] == 1,
        "other": (rdf["release"] == 0) & (rdf["post_release"] == 0),
    }
    ax.boxplot([rdf.loc[m, "quantile_residual"] for m in groups.values()],
               tick_labels=list(groups.keys()))
    ax.axhline(0, color="k", lw=0.8)
    ax.set_title("by release status")
    fig.tight_layout()
    fig.savefig(out / "residuals.png", dpi=110)
    plt.close(fig)

(RESULTS / "criticism.json").write_text(json.dumps(criticism, indent=2, default=str))

# --------------------------------------------------------------- LOO comparison
cmp = azs.compare({k: idatas[k] for k in tk.MODEL_KINDS}, round_to="none")
cmp.to_csv(RESULTS / "model_comparison.csv")
print(cmp.to_string())
azp.plot_compare(cmp)
save(None, RESULTS / "model_comparison.png")

print(json.dumps({k: {"ppc": v["ppc_tstats"], "res": v["residuals"],
                      "pit_gt_0.99": v["days_loo_pit_gt_0.99"]}
                  for k, v in criticism.items()}, indent=1, default=str))
