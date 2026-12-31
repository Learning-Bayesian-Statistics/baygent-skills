"""Steps 6-9 after sampling: plots, school estimates, targeted PPCs, cross-checks,
model comparison and prior sensitivity. Writes everything to RESULTS and a
results.json with the numbers the report quotes.

Intervals: 89% equal-tailed (ArviZ default), stated wherever reported.
"""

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
import xarray as xr  # noqa: E402

from models import load_data, partial_pooling  # noqa: E402
from school_utils import conditional_school_mean, icc, shrinkage_factor, school_summaries  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

RESULTS = "school-scores-hierarchical"
RANDOM_SEED = sum(map(ord, "school-scores-hierarchical-postprocess-v1"))
CI = 0.89
LO, HI = (1 - CI) / 2, 1 - (1 - CI) / 2
rng = np.random.default_rng(RANDOM_SEED)
out = {}


def eti(da, dims=("chain", "draw")):
    q = da.quantile([LO, HI], dim=list(dims))
    return q.sel(quantile=LO), q.sel(quantile=HI)


def stack(da):
    return da.stack(sample=("chain", "draw")).transpose("sample", ...)


def summ(da, dims=("chain", "draw")):
    lo, hi = eti(da, dims)
    return {"mean": float(da.mean(dims)), "sd": float(da.std(dims)), "eti89": [float(lo), float(hi)]}


# ------------------------------------------------------------------ load
df, idx, coords = load_data()
truth = json.load(open("data/true_params.json"))
dt = az.from_netcdf(os.path.join(RESULTS, "inference_data.nc"))
dt_hn = az.from_netcdf(os.path.join(RESULTS, "comparison", "partial_pooling_halfnormal.nc"))
dt_cp = az.from_netcdf(os.path.join(RESULTS, "comparison", "complete_pooling.nc"))
dt_np = az.from_netcdf(os.path.join(RESULTS, "comparison", "no_pooling.nc"))
post = dt["posterior"].ds

# Alignment guard: posterior school coords must equal the sorted labels used for idx
ss = school_summaries(df)
assert list(post["school"].values) == list(ss.index) == list(coords["school"]), "school label misalignment"
n = xr.DataArray(ss["n"].to_numpy(), dims="school", coords={"school": ss.index})
ybar = xr.DataArray(ss["mean"].to_numpy(), dims="school", coords={"school": ss.index})

# ------------------------------------------------------------------ summary + convergence
HYPER = ["mu", "sigma_school", "sigma_student", "icc"]
summary = azs.summary(dt, var_names=HYPER + ["theta"])
summary.to_csv(os.path.join(RESULTS, "summary.csv"))
full = azs.summary(dt)  # every posterior variable, incl. z_school, for max R-hat
out["convergence"] = {
    "max_rhat": float(full["r_hat"].max()),
    "min_ess_bulk": float(full["ess_bulk"].min()),
    "min_ess_tail": float(full["ess_tail"].min()),
    "divergences": int(dt["sample_stats"]["diverging"].sum()),
    "chains": int(post.sizes["chain"]),
    "draws_per_chain": int(post.sizes["draw"]),
}
print(summary.to_string())

azp.plot_trace(dt, var_names=HYPER).savefig(os.path.join(RESULTS, "trace.png"))
azp.plot_rank(dt, var_names=HYPER).savefig(os.path.join(RESULTS, "rank.png"))
azp.plot_pair(dt, var_names=["mu", "sigma_school", "sigma_student"],
              visuals={"divergence": True}).savefig(os.path.join(RESULTS, "pair.png"))
corr = np.corrcoef(np.vstack([stack(post[v]).values for v in ["mu", "sigma_school", "sigma_student"]]))
out["posterior_correlations"] = {
    "mu~sigma_school": float(corr[0, 1]), "mu~sigma_student": float(corr[0, 2]),
    "sigma_school~sigma_student": float(corr[1, 2]),
}

# ------------------------------------------------------------------ variance decomposition
tau, sigma, mu = post["sigma_school"], post["sigma_student"], post["mu"]
icc_draws = post["icc"]
assert np.allclose(icc_draws, icc(tau.values, sigma.values))  # Deterministic == helper
sd_fp = post["theta"].std("school", ddof=1)  # finite-population SD of THESE 15 schools
theta_new = mu + tau * xr.DataArray(rng.standard_normal(mu.shape), dims=mu.dims)  # a new school
out["variance"] = {
    "mu": summ(mu), "sigma_school": summ(tau), "sigma_student": summ(sigma), "icc": summ(icc_draws),
    "icc_median": float(icc_draws.median()),
    "P(icc>0.05)": float((icc_draws > 0.05).mean()),
    "P(icc>0.10)": float((icc_draws > 0.10).mean()),
    "P(icc>0.30)": float((icc_draws > 0.30).mean()),
    "P(icc>0.50)": float((icc_draws > 0.50).mean()),
    "finite_pop_sd_15_schools": summ(sd_fp),
    "new_school_mean_eti89": [float(v) for v in eti(theta_new)],
}

# ------------------------------------------------------------------ school-level estimates
theta = post["theta"]
B = shrinkage_factor(n, tau, sigma)  # (chain, draw, school) weight on the grand mean
# rank within each draw, 1 = highest school mean (continuous draws -> no ties)
rank = xr.apply_ufunc(
    lambda a: a.shape[-1] - np.argsort(np.argsort(a, axis=-1), axis=-1),
    theta, input_core_dims=[["school"]], output_core_dims=[["school"]],
)
th_lo, th_hi = eti(theta)
rk_lo, rk_hi = eti(rank)
np_theta = dt_np["posterior"].ds["theta"]
np_lo, np_hi = eti(np_theta)
est = pd.DataFrame({
    "n_students": ss["n"],
    "raw_mean": ss["mean"].round(2),
    "raw_sd": ss["sd"].round(2),
    "no_pooling_mean": np_theta.mean(("chain", "draw")).values.round(2),
    "no_pooling_eti89_low": np_lo.values.round(2), "no_pooling_eti89_high": np_hi.values.round(2),
    "partial_pooling_mean": theta.mean(("chain", "draw")).values.round(2),
    "partial_pooling_sd": theta.std(("chain", "draw")).values.round(2),
    "partial_pooling_eti89_low": th_lo.values.round(2), "partial_pooling_eti89_high": th_hi.values.round(2),
    "shrinkage_weight_on_grand_mean": B.mean(("chain", "draw")).values.round(3),
    "P(above_average_school_mu)": (theta > mu).mean(("chain", "draw")).values.round(3),
    "rank_median(1=highest)": rank.median(("chain", "draw")).values,
    "rank_eti89_low": rk_lo.values, "rank_eti89_high": rk_hi.values,
    "true_school_mean(synthetic)": [round(truth["school_means"][s], 2) for s in ss.index],
}, index=ss.index)
est.index.name = "school"
est.to_csv(os.path.join(RESULTS, "school_estimates.csv"))
print(est.to_string())
widths_pp = (th_hi - th_lo).values
widths_np = (np_hi - np_lo).values
out["school_estimates"] = {
    "shrinkage_weight_n5_mean": float(est.loc[est.n_students == 5, "shrinkage_weight_on_grand_mean"].mean()),
    "shrinkage_weight_n30": float(est.loc[est.n_students == 30, "shrinkage_weight_on_grand_mean"].iloc[0]),
    "interval_width_ratio_pp_over_np_n5": float(np.mean(widths_pp[ss["n"].to_numpy() == 5] / widths_np[ss["n"].to_numpy() == 5])),
    "interval_width_ratio_pp_over_np_n30": float(np.mean(widths_pp[ss["n"].to_numpy() == 30] / widths_np[ss["n"].to_numpy() == 30])),
    "n_schools_P_above_gt_0.9": int((est["P(above_average_school_mu)"] > 0.9).sum()),
    "n_schools_P_above_lt_0.1": int((est["P(above_average_school_mu)"] < 0.1).sum()),
}

pc = azp.plot_forest(dt, var_names=["theta"], combined=True)
pc.savefig(os.path.join(RESULTS, "forest.png"))
azp.plot_dist(dt, var_names=HYPER).savefig(os.path.join(RESULTS, "posterior_hyper.png"))

# Shrinkage plot (no ArviZ equivalent): raw/no-pooling vs partial pooling, sized by n
fig, ax = plt.subplots(figsize=(8, 5.5))
order = np.argsort(ss["mean"].to_numpy())
ypos = np.arange(len(order))
labs = ss.index.to_numpy()[order]
ax.errorbar(est["no_pooling_mean"].to_numpy()[order], ypos + 0.15,
            xerr=[est["no_pooling_mean"].to_numpy()[order] - np_lo.values[order],
                  np_hi.values[order] - est["no_pooling_mean"].to_numpy()[order]],
            fmt="o", color="0.6", label="No pooling (each school alone)", capsize=0)
ax.errorbar(est["partial_pooling_mean"].to_numpy()[order], ypos - 0.15,
            xerr=[est["partial_pooling_mean"].to_numpy()[order] - th_lo.values[order],
                  th_hi.values[order] - est["partial_pooling_mean"].to_numpy()[order]],
            fmt="o", color="C0", label="Partial pooling (hierarchical)", capsize=0)
ax.axvline(float(mu.mean()), color="k", ls=":", label="Average school mean mu (posterior mean)")
ax.set_yticks(ypos, [f"{s} (n={int(k)})" for s, k in zip(labs, ss["n"].to_numpy()[order])])
ax.set_xlabel("School mean score (points); bars = 89% ETI")
ax.set_title("Shrinkage: small schools are pulled toward the average school (mu)")
ax.legend(loc="lower right", fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(RESULTS, "shrinkage.png"), dpi=130)
plt.close(fig)

# ------------------------------------------------------------------ cross-check 1: Rao-Blackwell parity
# E[theta_j | y] = E_{mu,tau,sigma | y}[ conditional precision-weighted mean ]. If the
# indexing or the model were wrong, the MCMC means of theta would not match this.
def rb_parity(ybar_, n_):
    """Per-draw difference theta - E[theta | y, mu, tau, sigma]; z = mean / MCSE(difference)."""
    d = (theta - conditional_school_mean(ybar_, n_, mu, tau, sigma)).transpose("chain", "draw", "school")
    m = azs.mcse(xr.Dataset({"d": d}))
    m = getattr(m, "ds", m)["d"]
    return d.mean(("chain", "draw")), d.mean(("chain", "draw")) / m


diff, z = rb_parity(ybar, n)
# Negative control: the same check with school labels permuted (a simulated indexing bug)
perm = np.roll(np.arange(len(ss)), 1)
diff_bad, z_bad = rb_parity(ybar.copy(data=ybar.values[perm]), n.copy(data=n.values[perm]))
out["rao_blackwell_parity"] = {
    "max_abs_diff_points": float(abs(diff).max()),
    "max_abs_z": float(abs(z).max()),
    "z_by_school": [round(float(v), 2) for v in z.values],
    "pass_bar": "max |z| < 4 (max of 15 |N(0,1)| exceeds 4 with prob < 0.001)",
    "passed": bool(float(abs(z).max()) < 4),
    "negative_control_permuted_labels_max_abs_z": float(abs(z_bad).max()),
    "negative_control_max_abs_diff_points": float(abs(diff_bad).max()),
}

# ------------------------------------------------------------------ cross-check 2: parameter recovery (synthetic data only)
true_theta = xr.DataArray([truth["school_means"][s] for s in ss.index], dims="school", coords={"school": ss.index})
in_eti = ((true_theta >= th_lo) & (true_theta <= th_hi)).values
rmse = lambda a: float(np.sqrt(np.mean((np.asarray(a) - true_theta.values) ** 2)))  # noqa: E731
small = ss["n"].to_numpy() <= 8
out["parameter_recovery"] = {
    p: {"true": truth[k], "eti89": out["variance"][p]["eti89"],
        "covered": bool(out["variance"][p]["eti89"][0] <= truth[k] <= out["variance"][p]["eti89"][1])}
    for p, k in [("mu", "mu"), ("sigma_school", "tau"), ("sigma_student", "sigma"), ("icc", "icc")]
}
out["parameter_recovery"]["school_means_covered_by_89eti"] = f"{int(in_eti.sum())}/{in_eti.size}"
out["parameter_recovery"]["rmse_vs_true_school_means"] = {
    "raw_means": rmse(ss["mean"]), "partial_pooling_means": rmse(est["partial_pooling_mean"]),
    "raw_means_small_schools(n<=8)": float(np.sqrt(np.mean((ss["mean"].to_numpy()[small] - true_theta.values[small]) ** 2))),
    "partial_pooling_small_schools(n<=8)": float(np.sqrt(np.mean((est["partial_pooling_mean"].to_numpy()[small] - true_theta.values[small]) ** 2))),
    "note": "single synthetic dataset; illustrates, does not prove, the average benefit of pooling",
}

# ------------------------------------------------------------------ posterior predictive checks
azp.plot_ppc_dist(dt).savefig(os.path.join(RESULTS, "posterior_predictive.png"))
idx_np = np.asarray(idx)


def sd_of_school_means(y):
    """Between-school dispersion: SD of the 15 school means (the quantity behind the ICC)."""
    means = np.bincount(idx_np, weights=y) / np.bincount(idx_np)
    return np.std(means, ddof=1)


def mean_within_school_sd(y):
    sds = [np.std(y[idx_np == j], ddof=1) for j in range(idx_np.max() + 1)]
    return float(np.mean(sds))


azp.plot_ppc_tstat(dt, t_stat=sd_of_school_means).savefig(os.path.join(RESULTS, "ppc_sd_school_means.png"))

yrep = stack(dt["posterior_predictive"].ds["score"]).values  # (S, N)
yobs = df["score"].to_numpy()
stats = {
    "mean": np.mean, "sd": lambda y: np.std(y, ddof=1), "min": np.min, "max": np.max,
    "sd_of_school_means": sd_of_school_means, "mean_within_school_sd": mean_within_school_sd,
    "skewness": lambda y: float(np.mean(((y - y.mean()) / y.std()) ** 3)),
}
sub = yrep[rng.choice(yrep.shape[0], size=2000, replace=False)]  # 2000 draws is plenty for p-values
ppp = {}
for name, f in stats.items():
    t_rep = np.apply_along_axis(f, 1, sub)
    t_obs = f(yobs)
    ppp[name] = {"observed": float(t_obs), "rep_eti89": np.quantile(t_rep, [LO, HI]).round(2).tolist(),
                 "P(T_rep >= T_obs)": float(np.mean(t_rep >= t_obs))}
out["ppc_test_statistics"] = ppp

# per-school PPC of mean and SD
rep_means = np.stack([sub[:, idx_np == j].mean(1) for j in range(len(ss))], axis=1)
rep_sds = np.stack([sub[:, idx_np == j].std(1, ddof=1) for j in range(len(ss))], axis=1)
p_mean = (rep_means >= ss["mean"].to_numpy()).mean(0)
p_sd = (rep_sds >= ss["sd"].to_numpy()).mean(0)
out["ppc_per_school"] = {
    "pvalue_mean_range": [float(p_mean.min()), float(p_mean.max())],
    "pvalue_sd_range": [float(p_sd.min()), float(p_sd.max())],
    "schools_sd_p_outside_0.05_0.95": [s for s, p in zip(ss.index, p_sd) if p < 0.05 or p > 0.95],
    "schools_mean_p_outside_0.05_0.95": [s for s, p in zip(ss.index, p_mean) if p < 0.05 or p > 0.95],
}
fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharey=True)
for ax, rep, obs, lab in [(axes[0], rep_means, ss["mean"].to_numpy(), "school mean"),
                          (axes[1], rep_sds, ss["sd"].to_numpy(), "school SD")]:
    lo, hi = np.quantile(rep, [LO, HI], axis=0)
    ax.hlines(np.arange(len(ss)), lo, hi, color="C0", alpha=0.6, label="89% predictive interval")
    ax.plot(obs, np.arange(len(ss)), "ko", ms=4, label="observed")
    ax.set_xlabel(f"Replicated {lab} (points)")
axes[0].set_yticks(np.arange(len(ss)), [f"{s} (n={k})" for s, k in zip(ss.index, ss["n"])])
axes[0].legend(fontsize=8, loc="lower right")
fig.suptitle("Per-school posterior predictive check")
fig.tight_layout()
fig.savefig(os.path.join(RESULTS, "ppc_per_school.png"), dpi=130)
plt.close(fig)

# ------------------------------------------------------------------ model comparison (LOO)
cmp = azs.compare({"partial_pooling": dt, "complete_pooling": dt_cp, "no_pooling": dt_np}, round_to=2)
cmp.to_csv(os.path.join(RESULTS, "model_comparison.csv"))
print(cmp.to_string())
try:
    azp.plot_compare(cmp).savefig(os.path.join(RESULTS, "model_comparison.png"))
except Exception as e:  # plotting is a convenience; the table is the record
    print("plot_compare failed:", e)
khat = {}
for name, d in {"partial_pooling": dt, "complete_pooling": dt_cp, "no_pooling": dt_np}.items():
    lo_ = azs.loo(d, pointwise=True)
    k = np.asarray(lo_.pareto_k)
    khat[name] = {"max_k": float(np.nanmax(k)), "n_k_gt_good_k": int(np.sum(k > lo_.good_k)),
                  "good_k": float(lo_.good_k), "elpd": float(lo_.elpd), "se": float(lo_.se), "p_loo": float(lo_.p)}
out["loo"] = khat
out["comparison_table"] = json.loads(cmp.to_json(orient="index"))

# ------------------------------------------------------------------ prior sensitivity (power-scaling)
# Primary: power-scale only the top-level priors (references/sensitivity.md: in hierarchical
# models power-scale the hyperpriors, not the group-level effects). Power-scaling the
# z_school ~ N(0, 1) prior would rescale the population distribution itself -- a change
# of model structure, not of a hyperprior -- so it is reported separately for transparency.
TOP_PRIORS = ["mu", "sigma_school", "sigma_student"]
ps = azs.psense_summary(dt, var_names=HYPER, prior_var_names=TOP_PRIORS)
ps_all = azs.psense_summary(dt, var_names=HYPER)
print(ps)
print(ps_all)
with open(os.path.join(RESULTS, "psense.json"), "w") as f:
    f.write(ps.to_json(orient="index"))
with open(os.path.join(RESULTS, "psense_all_priors_incl_z_school.json"), "w") as f:
    f.write(ps_all.to_json(orient="index"))
azp.plot_psense_dist(dt, var_names=HYPER, prior_var_names=TOP_PRIORS).savefig(os.path.join(RESULTS, "psense.png"))

# ------------------------------------------------------------------ how typical is this synthetic dataset?
from school_utils import simulate_scores  # noqa: E402

g = df.groupby("school")["score"]
nn, sd_ = g.size(), g.std(ddof=1)
pooled_sd = float(np.sqrt(((nn - 1) * sd_**2).sum() / (nn.sum() - len(nn))))
sim_pooled = []
for seed in range(1000):
    d_, _ = simulate_scores(seed=seed)
    g_ = d_.groupby("school")["score"]
    n_, s_ = g_.size(), g_.std(ddof=1)
    sim_pooled.append(np.sqrt(((n_ - 1) * s_**2).sum() / (n_.sum() - len(n_))))
sim_pooled = np.asarray(sim_pooled)
out["data_typicality"] = {
    "pooled_within_school_sd_in_data": pooled_sd,
    "mean_pooled_sd_over_1000_seeds": float(sim_pooled.mean()),
    "frac_seeds_with_pooled_sd_ge_observed": float((sim_pooled >= pooled_sd).mean()),
    "mean_of_raw_school_means": float(ss["mean"].mean()),
    "mean_of_true_realised_school_means": float(np.mean(list(truth["school_means"].values()))),
    "student_weighted_mean_score": float(df["score"].mean()),
}
# Sampling error of the raw school means against the TRUE realised school means
_tm = np.array([truth["school_means"][s] for s in ss.index])
_z = (ss["mean"].to_numpy() - _tm) / (truth["sigma"] / np.sqrt(ss["n"].to_numpy()))
from scipy import stats as _st  # noqa: E402
out["data_typicality"].update({
    "mean_sampling_error_raw_school_means": float(np.mean(ss["mean"].to_numpy() - _tm)),
    "combined_z_sampling_error": float(_z.sum() / np.sqrt(len(_z))),
    "combined_z_one_sided_p": float(1 - _st.norm.cdf(_z.sum() / np.sqrt(len(_z)))),
    "S12_sampling_error_z": float(_z[list(ss.index).index("S12")]),
    "corr_school_size_vs_raw_mean": float(np.corrcoef(ss["n"], ss["mean"])[0, 1]),
    "corr_school_size_vs_true_mean": float(np.corrcoef(ss["n"], _tm)[0, 1]),
})
# Rank and wrong-side-call bookkeeping for the report
_r = rank.stack(sample=("chain", "draw"))
out["school_estimates"].update({
    "S13_P_rank_15": float((_r.sel(school="S13") == 15).mean()),
    "S13_P_rank_ge_13": float((_r.sel(school="S13") >= 13).mean()),
})
_p = est["P(above_average_school_mu)"]
_conf = _p[(_p > 0.9) | (_p < 0.1)]
_m = np.minimum(_conf, 1 - _conf)
out["school_estimates"].update({
    "n_confident_schools": int(len(_conf)),
    "expected_wrong_side_calls": float(_m.sum()),
    "P_at_least_one_wrong_side": float(1 - np.prod(1 - _m)),
})

# ------------------------------------------------------------------ prior-family robustness: HalfNormal(10) on sigma_school
post_hn = dt_hn["posterior"].ds
diag_hn = azs.summary(dt_hn)
out["prior_family_robustness"] = {
    "halfnormal_fit": {"max_rhat": float(diag_hn["r_hat"].max()), "min_ess_bulk": float(diag_hn["ess_bulk"].min()),
                       "min_ess_tail": float(diag_hn["ess_tail"].min()),
                       "divergences": int(dt_hn["sample_stats"]["diverging"].sum())},
    "icc_gamma_prior": summ(post["icc"]), "icc_halfnormal_prior": summ(post_hn["icc"]),
    "sigma_school_gamma_prior": summ(post["sigma_school"]), "sigma_school_halfnormal_prior": summ(post_hn["sigma_school"]),
    "max_abs_diff_school_posterior_means": float(abs(post["theta"].mean(("chain", "draw")) - post_hn["theta"].mean(("chain", "draw"))).max()),
}

# ICC: prior vs posterior (main), plus posterior under the HalfNormal alternative
model = partial_pooling(df, idx, coords, "gamma")
icc_prior = pm.draw(model["icc"], draws=8000, random_seed=rng)
fig, ax = plt.subplots(figsize=(7, 4))
bins = np.linspace(0, 1, 81)
ax.hist(icc_prior, bins=bins, density=True, histtype="step", color="0.5", ls="--", lw=1.5, label="Prior (Gamma(2, 0.3) on sigma_school)")
ax.hist(stack(post["icc"]).values, bins=bins, density=True, histtype="stepfilled", alpha=0.45, color="C0", label="Posterior (main model)")
ax.hist(stack(post_hn["icc"]).values, bins=bins, density=True, histtype="step", color="C1", lw=1.5, label="Posterior (HalfNormal(10) on sigma_school)")
ax.axvline(truth["icc"], color="k", lw=1, label=f"True ICC used to simulate ({truth['icc']:.2f})")
ax.set_xlim(0, 0.8)
ax.set_xlabel("ICC = share of score variance between schools")
ax.set_ylabel("density")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(RESULTS, "icc_posterior.png"), dpi=130)
plt.close(fig)

# ------------------------------------------------------------------ versions + seeds
out["software"] = {"pymc": pm.__version__, "arviz": az.__version__, "arviz_stats": azs.__version__,
                   "arviz_plots": azp.__version__, "nutpie": __import__("nutpie").__version__,
                   "numpy": np.__version__}
out["seeds"] = {"data": truth["seed"], "fit": sum(map(ord, "school-scores-hierarchical-v1")), "postprocess": RANDOM_SEED}

with open(os.path.join(RESULTS, "results.json"), "w") as f:
    json.dump(out, f, indent=2, default=float)
print(json.dumps(out, indent=2, default=float))
