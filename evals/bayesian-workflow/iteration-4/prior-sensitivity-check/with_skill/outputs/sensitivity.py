"""Prior sensitivity analysis for the program effect -- the colleague's question.

1. Full MCMC refits under 5 priors on the program effect (+2 structural no-trend fits)
2. Power-scaling decomposition: which top-level prior moves the rate ratio?
3. Data-only estimate (divide the weak prior out), prior-data conflict, prior weight
4. Normal-approximation sensitivity map over (prior centre, prior sd), validated
   against every MCMC refit, plus tipping points for a skeptic
"""

import json
import os

import arviz_plots as azp
import arviz_stats as azs
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymc as pm
import xarray as xr
from scipy import stats

from helpers import (
    decision_summary,
    grid_posterior,
    likelihood_from_posterior,
    normal_update,
    prior_data_conflict,
)
from model import EFFECT_PRIORS, build_model

RANDOM_SEED = sum(map(ord, "safety-program-sensitivity-refits"))
rng = np.random.default_rng(RANDOM_SEED)
RESULTS = "safety-program"
REFITS = os.path.join(RESULTS, "refits")
os.makedirs(REFITS, exist_ok=True)
TOP_LEVEL_PRIORS = ["intercept", "sigma_factory", "season", "trend", "log_rr", "sigma_effect", "nb_alpha"]

df = pd.read_csv("data/injuries.csv")
truth = json.load(open("data/truth.json"))

SCENARIOS = [  # (name, effect prior, include_trend)
    ("informative", "informative", True),
    ("informative_discounted", "informative_discounted", True),
    ("informative_studentt", "informative_studentt", True),
    ("weakly_informative", "weakly_informative", True),
    ("skeptical", "skeptical", True),
    ("informative_no_trend", "informative", False),
    ("weakly_informative_no_trend", "weakly_informative", False),
]


def prior_logpdf(spec):
    if spec["family"] == "normal":
        return stats.norm(spec["mu"], spec["sigma"]).logpdf
    return stats.t(spec["nu"], spec["mu"], spec["sigma"]).logpdf


def prior_rr_eti89(spec):
    dist = (
        stats.norm(spec["mu"], spec["sigma"])
        if spec["family"] == "normal"
        else stats.t(spec["nu"], spec["mu"], spec["sigma"])
    )
    return [float(np.exp(dist.ppf(0.055))), float(np.exp(dist.ppf(0.945)))]


# ---------------------------------------------------------------- 1. refits
rows, fits = [], {}
for name, prior_name, include_trend in SCENARIOS:
    spec = EFFECT_PRIORS[prior_name]
    model = build_model(df, spec, include_trend=include_trend)
    with model:
        prior = pm.sample_prior_predictive(draws=4000, var_names=["log_rr", "rate_ratio"], random_seed=rng)
        idt = pm.sample(
            nuts_sampler="nutpie",
            nuts_sampler_kwargs={"low_rank_modified_mass_matrix": True},
            chains=4,
            draws=1000,
            tune=1000,
            random_seed=rng,
            progressbar=False,
        )
        pm.compute_log_likelihood(idt, model=model, progressbar=False)
        pm.stats.compute_log_prior(idt, model=model, progressbar=False)
    idt["prior"] = prior["prior"]

    has_errors, diag = azs.diagnose(idt, return_diagnostics=True, show_diagnostics=False)
    key = ["log_rr", "sigma_effect", "sigma_factory", "nb_alpha"] + (["trend"] if include_trend else [])
    summ = azs.summary(idt, var_names=key, kind="diagnostics")
    cjs_prior = float(azs.psense(idt, var_names=["rate_ratio"], group="prior", group_var_names=["log_rr"])["rate_ratio"])
    cjs_like = float(azs.psense(idt, var_names=["rate_ratio"], group="likelihood")["rate_ratio"])

    res = decision_summary(idt.posterior["log_rr"].values)
    res.update(
        scenario=name,
        effect_prior=prior_name,
        include_trend=include_trend,
        prior_spec=spec,
        prior_rr_eti89=prior_rr_eti89(spec),
        trend_mean=float(idt.posterior["trend"].mean()) if include_trend else None,
        sigma_effect_mean=float(idt.posterior["sigma_effect"].mean()),
        psense_prior_cjs_rate_ratio=cjs_prior,
        psense_likelihood_cjs_rate_ratio=cjs_like,
        converged=not has_errors,
        n_divergences=int(idt.sample_stats["diverging"].sum()),
        max_rhat=float(summ["r_hat"].max()),
        min_ess_bulk=float(summ["ess_bulk"].min()),
        min_ess_tail=float(summ["ess_tail"].min()),
        log_rr_skewness=float(stats.skew(idt.posterior["log_rr"].values.ravel())),
    )
    rows.append(res)
    fits[name] = idt
    # keep the refit files small: posterior, prior, sample_stats only
    idt.filter(lambda n: n.name in ("posterior", "prior", "sample_stats")).to_netcdf(
        os.path.join(REFITS, f"{name}.nc")
    )
    print(f"{name:30s} RR median {res['rr_median']:.3f} 89%ETI {np.round(res['rr_eti89'], 3)} "
          f"P(RR<1)={res['p_rr_lt_1']:.3f} P(RR<0.9)={res['p_rr_lt_0.9']:.3f} "
          f"cjs_prior={cjs_prior:.3f} ok={not has_errors} div={res['n_divergences']}")

table = pd.DataFrame(rows).set_index("scenario")

# ------------------------------------------- 2. which prior moves the rate ratio?
main = azs.convert_to_datatree(os.path.join(RESULTS, "inference_data.nc")) if hasattr(
    azs, "convert_to_datatree"
) else xr.open_datatree(os.path.join(RESULTS, "inference_data.nc"))
per_prior_cjs = {
    p: float(azs.psense(main, var_names=["rate_ratio"], group="prior", group_var_names=[p])["rate_ratio"])
    for p in TOP_LEVEL_PRIORS
}
print("per-prior CJS on rate_ratio (main fit):", per_prior_cjs)

# -------------------------------- 3. data-only estimate, conflict, prior weight
weak = table.loc["weakly_informative"]
wspec = EFFECT_PRIORS["weakly_informative"]
like_mu, like_sd = likelihood_from_posterior(
    weak["log_rr_mean"], weak["log_rr_sd"], wspec["mu"], wspec["sigma"]
)
ispec = EFFECT_PRIORS["informative"]
z_conflict, p_conflict = prior_data_conflict(ispec["mu"], ispec["sigma"], like_mu, like_sd)
prior_weight = {
    n: float((1 / s["sigma"] ** 2) / (1 / s["sigma"] ** 2 + 1 / like_sd**2))
    for n, s in EFFECT_PRIORS.items()
    if s["family"] == "normal"
}
weak_nt = table.loc["weakly_informative_no_trend"]
like_mu_nt, like_sd_nt = likelihood_from_posterior(
    weak_nt["log_rr_mean"], weak_nt["log_rr_sd"], wspec["mu"], wspec["sigma"]
)

# ---------------------- 4. normal approximation, validated against the refits
validation = {}
for name, prior_name, include_trend in SCENARIOS:
    if not include_trend:
        continue
    approx = grid_posterior(prior_logpdf(EFFECT_PRIORS[prior_name]), like_mu, like_sd)
    mc = table.loc[name]
    validation[name] = {
        k: {"mcmc": float(mc[k]), "approx": approx[k], "abs_diff": abs(float(mc[k]) - approx[k])}
        for k in ("rr_median", "p_rr_lt_1", "p_rr_lt_0.9", "p_rr_lt_0.8")
    }
max_abs_diff = max(v["abs_diff"] for d in validation.values() for v in d.values())
print(f"normal-approx validation: max abs diff vs MCMC = {max_abs_diff:.4f}")

# Sensitivity map over (prior centre, prior sd)
centres = np.linspace(0.60, 1.10, 201)
sds = np.geomspace(0.025, 0.6, 200)
C, S = np.meshgrid(np.log(centres), sds)
pm_mu, pm_sd = normal_update(C, S, like_mu, like_sd)
P_lt1 = stats.norm.cdf(0, pm_mu, pm_sd)
P_lt09 = stats.norm.cdf(np.log(0.9), pm_mu, pm_sd)
RR_med = np.exp(pm_mu)


def skeptic_tipping_sd(threshold, target=0.95):
    """Smallest skeptical-prior sd (centred on RR=1) at which P(RR<threshold) >= target."""
    grid = np.geomspace(0.005, 1.0, 4000)
    mu, sd = normal_update(0.0, grid, like_mu, like_sd)
    ok = stats.norm.cdf(np.log(threshold), mu, sd) >= target
    return float(grid[ok][0]) if ok.any() else None


tipping = {
    "skeptic_sd_needed_for_P_rr_lt_1_ge_0.95": skeptic_tipping_sd(1.0, 0.95),
    "skeptic_sd_needed_for_P_rr_lt_1_ge_0.90": skeptic_tipping_sd(1.0, 0.90),
}
for k, v in list(tipping.items()):
    if v is not None:
        tipping[k.replace("sd_needed", "rr_eti89_of_that_prior")] = [
            float(np.exp(stats.norm.ppf(0.055, 0, v))), float(np.exp(stats.norm.ppf(0.945, 0, v)))
        ]

# ------------------------------------------------------------------ figures
# (a)/(b) forest + prior-vs-posterior figures: see sensitivity_plots.py (reads refits/)

trend_names = [n for n, _, t in SCENARIOS if t]

# (c) sensitivity map (normal approximation; no ArviZ equivalent)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
for ax, Z, levels, title in [
    (axes[0], P_lt1, [0.8, 0.9, 0.95, 0.99], "P(RR < 1): program reduces injuries at all"),
    (axes[1], RR_med, [0.75, 0.80, 0.85, 0.90, 0.95], "Posterior median rate ratio"),
]:
    cf = ax.contourf(centres, sds, Z, levels=20, cmap="viridis")
    cs = ax.contour(centres, sds, Z, levels=levels, colors="white", linewidths=1)
    ax.clabel(cs, fmt="%.2f", fontsize=8)
    fig.colorbar(cf, ax=ax)
    ax.set_yscale("log")
    ax.set_xlabel("Prior centre (rate ratio)")
    ax.set_ylabel("Prior sd on log rate ratio")
    ax.set_title(title, fontsize=10)
    for n in trend_names:
        s = EFFECT_PRIORS[table.loc[n, "effect_prior"]]
        if s["family"] != "normal":  # the map is for Normal priors only
            continue
        ax.plot(np.exp(s["mu"]), s["sigma"], "o", color="red" if n == "informative" else "orange",
                markeredgecolor="black")
        ax.annotate(n, (np.exp(s["mu"]), s["sigma"]), fontsize=8, color="black",
                    xytext=(5, 5), textcoords="offset points",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", alpha=0.8, lw=0))
    ax.axvline(np.exp(like_mu), color="red", ls=":", lw=1)
fig.suptitle(
    f"Prior sensitivity map (normal approx. validated vs MCMC refits, max |diff| = {max_abs_diff:.3f}); "
    f"dotted = data-only estimate RR={np.exp(like_mu):.2f}",
    fontsize=9,
)
fig.savefig(os.path.join(RESULTS, "sensitivity_map.png"), dpi=130)

# ------------------------------------------------------------------ outputs
recovery = {
    "true_rate_ratio": truth["true_rate_ratio"],
    "realized_mean_rr_30_factories": float(np.exp(truth["realized_mean_log_rr_30_factories"])),
    "true_trend_per_year": truth["trend_per_year"],
    "weak_prior_eti89_covers_truth": bool(
        weak["rr_eti89"][0] <= truth["true_rate_ratio"] <= weak["rr_eti89"][1]
    ),
    "informative_prior_eti89_covers_truth": bool(
        table.loc["informative", "rr_eti89"][0] <= truth["true_rate_ratio"] <= table.loc["informative", "rr_eti89"][1]
    ),
}
out = {
    "scenarios": json.loads(table.to_json(orient="index")),
    "per_prior_power_scaling_cjs_on_rate_ratio_main_fit": per_prior_cjs,
    "data_only_estimate_trend_model": {
        "log_rr_mean": like_mu,
        "log_rr_se": like_sd,
        "rr": float(np.exp(like_mu)),
        "rr_approx_eti89": [float(np.exp(like_mu + like_sd * stats.norm.ppf(q))) for q in (0.055, 0.945)],
    },
    "data_only_estimate_no_trend_model": {
        "log_rr_mean": like_mu_nt,
        "log_rr_se": like_sd_nt,
        "rr": float(np.exp(like_mu_nt)),
    },
    "prior_data_conflict_informative": {"z": z_conflict, "two_sided_p": p_conflict},
    "prior_share_of_posterior_precision": prior_weight,
    "normal_approx_validation": validation,
    "normal_approx_max_abs_diff": max_abs_diff,
    "tipping_points": tipping,
    "recovery_check": recovery,
    "pass_bars": {
        "recovery_weak_prior_covers_truth": recovery["weak_prior_eti89_covers_truth"],
        "psense_cjs_monotone_in_prior_strength": bool(
            table.loc["informative", "psense_prior_cjs_rate_ratio"]
            > table.loc["informative_discounted", "psense_prior_cjs_rate_ratio"]
            > table.loc["weakly_informative", "psense_prior_cjs_rate_ratio"]
        ),
        "normal_approx_within_0.02": bool(max_abs_diff <= 0.02),
        "all_refits_converged": bool(table["converged"].all()),
    },
}
with open(os.path.join(RESULTS, "sensitivity_results.json"), "w") as f:
    json.dump(out, f, indent=2)
cols = ["effect_prior", "include_trend", "prior_rr_eti89", "rr_median", "rr_eti89", "p_rr_lt_1",
        "p_rr_lt_0.9", "p_rr_lt_0.8", "trend_mean", "psense_prior_cjs_rate_ratio",
        "psense_likelihood_cjs_rate_ratio", "converged", "n_divergences", "max_rhat", "min_ess_bulk"]
table[cols].to_csv(os.path.join(RESULTS, "sensitivity_table.csv"))
print(json.dumps({k: v for k, v in out.items() if k != "scenarios"}, indent=2))
