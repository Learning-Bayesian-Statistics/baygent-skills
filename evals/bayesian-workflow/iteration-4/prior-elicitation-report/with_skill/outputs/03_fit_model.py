"""Step 3 - Fit the primary model (Bayesian ANCOVA with the elicited priors).

Workflow: model graph -> prior predictive check -> nutpie sampling -> save ->
posterior predictive -> log-likelihood / log-prior -> plots -> LOO -> prior sensitivity ->
clinical summaries -> counterfactual predictions -> parity & recovery checks.

Writes into bp-drug-ancova/ (see the report for what each file shows).
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import arviz_plots as azp
import arviz_stats as azs
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymc as pm
from arviz_stats import psense_summary

import bp_lib

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "bp-drug-ancova")
PARAMS = ["treatment_effect", "intercept", "baseline_slope", "sigma"]

RANDOM_SEED = sum(map(ord, "bp-drug-ancova-v1"))  # fixed, documented seed
rng = np.random.default_rng(RANDOM_SEED)


def save(pc, name):
    pc.savefig(os.path.join(RESULTS, name))
    plt.close("all")


df = bp_lib.load_trial()
with open(os.path.join(RESULTS, "priors.json")) as f:
    pj = json.load(f)
PRIORS = {k: tuple(pj[k]["params"]) for k in PARAMS}
print("Priors:", PRIORS)

model = bp_lib.build_ancova(df, PRIORS)
pm.model_to_graphviz(model).render(
    os.path.join(RESULTS, "model_graph"), format="png", cleanup=True
)

# ---------------------------------------------------------------------------------------
# Prior predictive check: what do our priors say the data should look like?
# ---------------------------------------------------------------------------------------
with model:
    prior_pred = pm.sample_prior_predictive(draws=1000, random_seed=rng)

save(azp.plot_ppc_dist(prior_pred, group="prior_predictive"), "prior_predictive.png")

sim = prior_pred.prior_predictive["sbp_post"]  # (chain, draw, patient)
treated = prior_pred.constant_data["treated"]
sim_arm_diff = sim.where(treated == 1).mean("patient") - sim.where(treated == 0).mean("patient")
prior_checks = {
    "share_sim_sbp_below_80": float((sim < 80).mean()),
    "share_sim_sbp_above_220": float((sim > 220).mean()),
    "sim_sbp_1st_99th_percentile": [float(sim.quantile(0.01)), float(sim.quantile(0.99))],
    "observed_sbp_post_range": [float(df["sbp_post"].min()), float(df["sbp_post"].max())],
    "sim_arm_difference_89pct_ETI": [float(sim_arm_diff.quantile(0.055)),
                                     float(sim_arm_diff.quantile(0.945))],
}
prior_checks["share_implausible_total"] = (
    prior_checks["share_sim_sbp_below_80"] + prior_checks["share_sim_sbp_above_220"]
)
# Decision rule from the skill: >10% clearly implausible draws -> tighten priors.
prior_checks["passes_10pct_rule"] = prior_checks["share_implausible_total"] < 0.10
with open(os.path.join(RESULTS, "prior_predictive_checks.json"), "w") as f:
    json.dump(prior_checks, f, indent=2)
print("Prior predictive checks:", json.dumps(prior_checks, indent=2))
assert prior_checks["passes_10pct_rule"], "Priors imply implausible BP values - fix before fitting"

# ---------------------------------------------------------------------------------------
# Inference: nutpie + low-rank mass matrix, 4 chains, fixed seed
# ---------------------------------------------------------------------------------------
with model:
    idata = pm.sample(
        nuts_sampler="nutpie",
        nuts_sampler_kwargs={"low_rank_modified_mass_matrix": True},
        chains=4,
        draws=2000,
        tune=1000,
        random_seed=rng,
    )
    pm.sample_posterior_predictive(idata, extend_inferencedata=True, random_seed=rng)
    pm.compute_log_likelihood(idata, model=model)  # LOO + LOO-PIT
    pm.stats.compute_log_prior(idata, model=model)  # prior sensitivity (psense)

# keep the prior draws next to the posterior (for prior-vs-posterior plots)
idata["prior"] = prior_pred["prior"]
idata.to_netcdf(os.path.join(RESULTS, "inference_data.nc"))  # save BEFORE post-processing
print("saved inference_data.nc")

azs.diagnose(idata)

# ---------------------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------------------
save(azp.plot_trace(idata, var_names=PARAMS), "trace.png")
save(azp.plot_rank(idata, var_names=PARAMS), "rank.png")
# Prior (blue) vs posterior (orange). Two plot_dist calls on one PlotCollection:
# azp.plot_prior_posterior (arviz-plots 1.3.2) rendered this unimodal Gaussian posterior
# (skew ~ 0, excess kurtosis ~ 0) with a spurious double peak, so we avoid it here.
pc = azp.plot_dist(
    idata, var_names=PARAMS, group="prior",
    visuals={"credible_interval": False, "point_estimate": False,
             "point_estimate_text": False, "dist": {"color": "C0"}},
)
pc = azp.plot_dist(
    idata, var_names=PARAMS, group="posterior", plot_collection=pc,
    visuals={"dist": {"color": "C1"}, "credible_interval": {"color": "C1"},
             "point_estimate": {"color": "C1"}, "point_estimate_text": False},
)
save(pc, "prior_posterior.png")
save(azp.plot_ppc_dist(idata), "posterior_predictive.png")
save(
    azp.plot_dist(idata, var_names=["treatment_effect"], ci_kind="eti", ci_prob=0.89),
    "posterior_treatment_effect.png",
)

# Targeted PPC: can the model reproduce each arm's mean and spread?
obs = idata.observed_data["sbp_post"]
pp = idata.posterior_predictive["sbp_post"]
arm = idata.constant_data["treated"]
tstats = {}
for label, stat in [("mean", "mean"), ("sd", "std")]:
    for arm_name, code in [("drug", 1), ("placebo", 0)]:
        rep = getattr(pp.where(arm == code), stat)("patient")
        o = float(getattr(obs.where(arm == code), stat)("patient"))
        tstats[f"{label}_{arm_name}"] = {
            "observed": round(o, 2),
            "replicated_89pct_ETI": [round(float(rep.quantile(0.055)), 2),
                                     round(float(rep.quantile(0.945)), 2)],
            "ppp_value": round(float((rep >= o).mean()), 3),
        }
for arm_name, code in [("drug", 1), ("placebo", 0)]:
    rep = (pp.where(arm == code) < 140).sum("patient") / int((arm == code).sum())
    o = float(((obs < 140) & (arm == code)).sum() / int((arm == code).sum()))
    tstats[f"share_below_140_{arm_name}"] = {
        "observed": round(o, 3),
        "replicated_89pct_ETI": [round(float(rep.quantile(0.055)), 3),
                                 round(float(rep.quantile(0.945)), 3)],
        "ppp_value": round(float((rep >= o).mean()), 3),
    }
for stat_name, fn in [("min", "min"), ("max", "max")]:
    rep = getattr(pp, fn)("patient")
    o = float(getattr(obs, fn)("patient"))
    tstats[stat_name] = {
        "observed": round(o, 2),
        "replicated_89pct_ETI": [round(float(rep.quantile(0.055)), 2),
                                 round(float(rep.quantile(0.945)), 2)],
        "ppp_value": round(float((rep >= o).mean()), 3),
    }
with open(os.path.join(RESULTS, "ppc_tstats.json"), "w") as f:
    json.dump(tstats, f, indent=2)
print("Targeted PPC:", json.dumps(tstats, indent=2))
save(azp.plot_ppc_tstat(idata, t_stat="std"), "ppc_tstat_sd.png")

# Residuals vs baseline, by arm (missed non-linearity or unequal spread?)
pp_mean = pp.mean(("chain", "draw"))
resid = (obs - pp_mean).to_numpy()
fig, ax = plt.subplots(figsize=(6.5, 4.2))
for code, name, c in [(0, "placebo", "#7f7f7f"), (1, "drug", "#1f77b4")]:
    m = df["treated"].to_numpy() == code
    ax.scatter(df["sbp_pre"].to_numpy()[m], resid[m], s=16, alpha=0.7, color=c,
               label=f"{name} (SD {resid[m].std(ddof=1):.1f})")
ax.axhline(0, color="k", ls="--", lw=0.8)
ax.set_xlabel("Baseline systolic BP (mmHg)")
ax.set_ylabel("Residual: observed - predicted (mmHg)")
ax.set_title("Residuals vs baseline")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(os.path.join(RESULTS, "residuals.png"), dpi=150)
plt.close(fig)

# ---------------------------------------------------------------------------------------
# LOO-CV
# ---------------------------------------------------------------------------------------
loo = azs.loo(idata, pointwise=True)
print(loo)
save(azp.plot_khat(loo), "khat.png")
loo_out = {
    "elpd": float(loo.elpd),
    "se": float(loo.se),
    "p_loo": float(loo.p),
    "max_pareto_k": float(np.max(loo.pareto_k.values)),
    "good_k": float(loo.good_k),
    "n_k_above_good_k": int((loo.pareto_k.values > loo.good_k).sum()),
}
with open(os.path.join(RESULTS, "loo.json"), "w") as f:
    json.dump(loo_out, f, indent=2)

# ---------------------------------------------------------------------------------------
# Prior sensitivity (power-scaling)
# ---------------------------------------------------------------------------------------
assert "log_likelihood" in idata and "log_prior" in idata
ps = psense_summary(idata, var_names=PARAMS)
print(ps)
with open(os.path.join(RESULTS, "psense.json"), "w") as f:
    f.write(ps.to_json(orient="index"))
# plot only the decision quantity (all four parameters are in psense.json)
save(azp.plot_psense_dist(idata, var_names=["treatment_effect"]), "psense.png")

# ---------------------------------------------------------------------------------------
# Summaries (89% ETI = ArviZ default; 95% ETI added for comparability with clinical reports)
# ---------------------------------------------------------------------------------------
summ = azs.summary(idata, var_names=PARAMS, round_to=3)
summ.to_csv(os.path.join(RESULTS, "summary.csv"))
summ95 = azs.summary(idata, var_names=PARAMS, ci_prob=0.95, kind="stats", round_to=3)
summ95.to_csv(os.path.join(RESULTS, "summary_95.csv"))
print(summ)
print(summ95)

tau = idata.posterior["treatment_effect"]
key = {
    "treatment_effect": {
        "mean": float(tau.mean()),
        "sd": float(tau.std()),
        "median": float(tau.median()),
        "eti_89": bp_lib.eti(tau, 0.89),
        "eti_95": bp_lib.eti(tau, 0.95),
        "eti_50": bp_lib.eti(tau, 0.50),
        "P(effect<0)": bp_lib.prob_below(tau, 0),
        "P(effect<-5)": bp_lib.prob_below(tau, -5),
        "P(effect<-10)": bp_lib.prob_below(tau, -10),
    }
}
for k in ["P(effect<0)", "P(effect<-5)", "P(effect<-10)"]:
    key["treatment_effect"][k + "_words"] = bp_lib.natural_frequency(key["treatment_effect"][k])

# ---------------------------------------------------------------------------------------
# Counterfactual: EXPECTED share of these patients below 140 mmHg at follow-up if all got the
# drug vs if all got placebo. Per posterior draw we average P(SBP < 140 | mu_i, sigma) over
# patients (Normal CDF). Simulating one reading per patient per arm instead would add
# reading noise that is independent between the two hypothetical arms -- a correlation the
# data cannot identify -- and widen the drug-vs-placebo contrast for no reason.
# ---------------------------------------------------------------------------------------
pre_c = idata.constant_data["sbp_pre_centered"].to_numpy()
shares = {
    arm_name: bp_lib.expected_share_below(idata.posterior, pre_c, treated=code)
    for arm_name, code in [("drug", 1), ("placebo", 0)]
}
diff_share = shares["drug"] - shares["placebo"]
assert bool((diff_share > 0).all()), "NNT undefined for draws with no benefit"
nnt = 1 / diff_share
key["controlled_below_140"] = {
    "method": "posterior expected share: mean over patients of Normal CDF((140 - mu_i)/sigma)",
    "drug_mean": float(shares["drug"].mean()),
    "drug_eti_89": bp_lib.eti(shares["drug"], 0.89),
    "placebo_mean": float(shares["placebo"].mean()),
    "placebo_eti_89": bp_lib.eti(shares["placebo"], 0.89),
    "difference_mean": float(diff_share.mean()),
    "difference_eti_89": bp_lib.eti(diff_share, 0.89),
    "nnt_from_mean_difference": float(1 / diff_share.mean()),
    "nnt_eti_89": bp_lib.eti(nnt, 0.89),
}

# Cross-check with the simulation route (pm.set_data + sample_posterior_predictive): the
# MEANS must agree; only the interval differs (it includes per-reading noise).
sim_shares = {}
for arm_name, code in [("drug", 1.0), ("placebo", 0.0)]:
    with model:
        pm.set_data({"treated": np.full(len(df), code)})
        cf = pm.sample_posterior_predictive(idata, predictions=True, random_seed=rng)
    sim_shares[arm_name] = (cf.predictions["sbp_post"] < 140).mean("patient")
for arm_name in shares:
    gap = abs(float(sim_shares[arm_name].mean()) - float(shares[arm_name].mean()))
    assert gap < 0.01, (arm_name, gap)
key["controlled_below_140"]["simulation_crosscheck_means"] = {
    k: float(v.mean()) for k, v in sim_shares.items()
}

# ---------------------------------------------------------------------------------------
# Silent-failure guards
#  (a) parity with classical OLS ANCOVA: with n=160 the likelihood dominates, so the
#      posterior mean must sit within ~0.3 mmHg of the least-squares estimate
#  (b) recovery of the generating value (synthetic data only)
# ---------------------------------------------------------------------------------------
X = np.column_stack([np.ones(len(df)), df["sbp_pre"] - df["sbp_pre"].mean(), df["treated"]])
beta_ols, res, *_ = np.linalg.lstsq(X, df["sbp_post"].to_numpy(), rcond=None)
resid_ols = df["sbp_post"].to_numpy() - X @ beta_ols
s2 = resid_ols @ resid_ols / (len(df) - X.shape[1])
se_ols = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
key["checks"] = {
    "ols_treatment_effect": float(beta_ols[2]),
    "ols_se": float(se_ols[2]),
    "ols_baseline_slope": float(beta_ols[1]),
    "posterior_minus_ols": float(tau.mean()) - float(beta_ols[2]),
    "parity_ok": abs(float(tau.mean()) - float(beta_ols[2])) < 0.3,
}
if bp_lib.is_synthetic():  # recovery check is only possible when we know the truth
    with open(os.path.join(HERE, "data", "true_params.json")) as f:
        truth = json.load(f)
    true_tau = truth["treatment_effect"]
    key["checks"].update({
        "true_treatment_effect": true_tau,
        "true_value_posterior_percentile": bp_lib.prob_below(tau, true_tau),
        "true_value_in_eti_89": bp_lib.eti(tau, 0.89)[0] <= true_tau <= bp_lib.eti(tau, 0.89)[1],
        "true_value_in_eti_95": bp_lib.eti(tau, 0.95)[0] <= true_tau <= bp_lib.eti(tau, 0.95)[1],
        "true_baseline_slope": truth["implied_baseline_slope"],
    })
assert key["checks"]["parity_ok"], key["checks"]

key["sampling"] = {
    "chains": int(idata.posterior.sizes["chain"]),
    "draws_per_chain": int(idata.posterior.sizes["draw"]),
    "tune": 1000,
    "random_seed": RANDOM_SEED,
    "sampler": "nutpie (low_rank_modified_mass_matrix=True)",
    "versions": {
        "pymc": pm.__version__,
        "arviz_stats": azs.__version__,
        "arviz_plots": azp.__version__,
        "nutpie": __import__("nutpie").__version__,
        "preliz": __import__("preliz").__version__,
    },
}
with open(os.path.join(RESULTS, "key_results.json"), "w") as f:
    json.dump(key, f, indent=2)
print(json.dumps(key, indent=2))
