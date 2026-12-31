"""Fit the main model (user's informative prior) and produce the canonical artifacts.

Outputs go to safety-program/ (the results slug folder).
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

from helpers import decision_summary
from model import EFFECT_PRIORS, build_model

RANDOM_SEED = sum(map(ord, "safety-program-prior-sensitivity"))
rng = np.random.default_rng(RANDOM_SEED)
RESULTS = "safety-program"
os.makedirs(RESULTS, exist_ok=True)
KEY_VARS = ["log_rr", "rate_ratio", "trend", "sigma_effect", "sigma_factory", "nb_alpha", "intercept"]

df = pd.read_csv("data/injuries.csv")
model = build_model(df, EFFECT_PRIORS["informative"], include_trend=True)

# --- Model graph ---
pm.model_to_graphviz(model).render(
    filename=os.path.join(RESULTS, "model_graph"), format="png", cleanup=True
)

with model:
    # --- Prior predictive check (inspected before fitting) ---
    prior_pred = pm.sample_prior_predictive(draws=1000, random_seed=rng)

y_prior = prior_pred.prior_predictive["injuries"]
prior_checks = {
    "count_quantiles_q01_q50_q95_q99": np.quantile(y_prior, [0.01, 0.5, 0.95, 0.99]).tolist(),
    "frac_factory_months_gt_20": float((y_prior > 20).mean()),
    "observed_max": int(df["injuries"].max()),
    "observed_mean": float(df["injuries"].mean()),
    "prior_mean_count_per_draw_q05_q50_q95": np.quantile(
        y_prior.mean("obs"), [0.05, 0.5, 0.95]
    ).tolist(),
    "baseline_per_100_fte_year_q05_q50_q95": np.quantile(
        np.exp(prior_pred.prior["intercept"]) * 1200, [0.05, 0.5, 0.95]
    ).tolist(),
    "rate_ratio_prior_eti89": np.quantile(prior_pred.prior["rate_ratio"], [0.055, 0.945]).tolist(),
}
with open(os.path.join(RESULTS, "prior_predictive.json"), "w") as f:
    json.dump(prior_checks, f, indent=2)
print("prior predictive:", json.dumps(prior_checks, indent=2))

# Counts: a rootogram reads better than a KDE (a few extreme prior draws stretch the
# KDE axis to >1000). 200 prior datasets, x-axis cut at 25 for legibility; the
# extreme tail is summarised numerically in prior_predictive.json.
pp_small = prior_pred.copy()
pp_small["prior_predictive"] = prior_pred["prior_predictive"].isel(draw=slice(0, 200))
pc = azp.plot_ppc_rootogram(pp_small, group="prior_predictive")
for ax in plt.gcf().axes:
    ax.set_xlim(-0.5, 25.5)
pc.savefig(os.path.join(RESULTS, "prior_predictive.png"))
plt.close("all")

with model:
    # --- Inference: nutpie + low-rank mass matrix, 4 chains ---
    idata = pm.sample(
        nuts_sampler="nutpie",
        nuts_sampler_kwargs={"low_rank_modified_mass_matrix": True},
        chains=4,
        draws=1000,
        tune=1000,
        random_seed=rng,
    )
# Save immediately after sampling
idata.to_netcdf(os.path.join(RESULTS, "inference_data_posterior_only.nc"))

with model:
    pm.sample_posterior_predictive(idata, extend_inferencedata=True, random_seed=rng)
    pm.compute_log_likelihood(idata, model=model)
    pm.stats.compute_log_prior(idata, model=model)
# attach the prior predictive so the file carries the full workflow
idata["prior"] = prior_pred["prior"]
idata["prior_predictive"] = prior_pred["prior_predictive"]
idata.to_netcdf(os.path.join(RESULTS, "inference_data.nc"))
os.remove(os.path.join(RESULTS, "inference_data_posterior_only.nc"))

assert "log_likelihood" in idata.children and "log_prior" in idata.children

# --- Convergence quick look (scripts/diagnose_model.py is run separately) ---
azs.diagnose(idata)

# --- Summary table ---
summary = azs.summary(idata, var_names=KEY_VARS + ["season", "factory_log_rr"])
summary.to_csv(os.path.join(RESULTS, "summary.csv"))
print(summary.loc[KEY_VARS])

# --- Plots ---
azp.plot_trace(idata, var_names=["log_rr", "trend", "sigma_effect", "sigma_factory", "nb_alpha", "intercept"]).savefig(
    os.path.join(RESULTS, "trace.png")
)
azp.plot_rank(idata, var_names=["log_rr", "trend", "sigma_effect", "sigma_factory", "nb_alpha"]).savefig(
    os.path.join(RESULTS, "rank.png")
)
azp.plot_forest(idata, var_names=["rate_ratio", "trend", "sigma_effect", "sigma_factory"], combined=True).savefig(
    os.path.join(RESULTS, "forest.png")
)
azp.plot_forest(idata, var_names=["factory_log_rr"], combined=True).savefig(
    os.path.join(RESULTS, "forest_factory_effects.png")
)
azp.plot_ppc_dist(idata, num_samples=100).savefig(os.path.join(RESULTS, "posterior_predictive.png"))
azp.plot_ppc_rootogram(idata).savefig(os.path.join(RESULTS, "ppc_rootogram.png"))
# Identifiability: with one common start date, the step (log_rr) and the trend trade off
azp.plot_pair(idata, var_names=["log_rr", "trend"], marginal=True, visuals={"divergence": True}).savefig(
    os.path.join(RESULTS, "pair_logrr_trend.png")
)
corr = float(
    np.corrcoef(
        idata.posterior["log_rr"].values.ravel(), idata.posterior["trend"].values.ravel()
    )[0, 1]
)

# --- LOO ---
loo = azs.loo(idata, pointwise=True)
print(loo)
azp.plot_khat(loo).savefig(os.path.join(RESULTS, "khat.png"))

# --- Prior sensitivity (power-scaling) ---
# (a) all TOP-LEVEL priors power-scaled jointly. The non-centred z's are excluded:
#     power-scaling their N(0,1) prior just rescales sigma_factory / sigma_effect and
#     inflates their CJS artificially (skill: power-scale only top-level priors);
# (b) only the effect prior power-scaled -- the colleague's question.
TOP_LEVEL_PRIORS = ["intercept", "sigma_factory", "season", "trend", "log_rr", "sigma_effect", "nb_alpha"]
ps_all = azs.psense_summary(idata, var_names=KEY_VARS, prior_var_names=TOP_LEVEL_PRIORS)
ps_all_incl_z = azs.psense_summary(idata, var_names=KEY_VARS)  # for transparency only
print("psense (all priors incl. z's -- NOT used, shown for transparency):\n", ps_all_incl_z)
ps_effect = azs.psense_summary(idata, var_names=KEY_VARS, prior_var_names=["log_rr"])
print("psense (all priors):\n", ps_all)
print("psense (effect prior only):\n", ps_effect)
with open(os.path.join(RESULTS, "psense.json"), "w") as f:
    f.write(ps_all.to_json(orient="index"))
with open(os.path.join(RESULTS, "psense_effect_prior.json"), "w") as f:
    f.write(ps_effect.to_json(orient="index"))
azp.plot_psense_dist(
    idata, var_names=["rate_ratio", "trend", "sigma_effect"], prior_var_names=TOP_LEVEL_PRIORS
).savefig(
    os.path.join(RESULTS, "psense.png")
)
azp.plot_psense_dist(
    idata, var_names=["rate_ratio", "trend"], prior_var_names=["log_rr"]
).savefig(os.path.join(RESULTS, "psense_effect_prior.png"))

# --- Headline decision quantities ---
headline = decision_summary(idata.posterior["log_rr"].values)
headline["corr_log_rr_trend"] = corr
headline["loo_elpd"] = float(loo.elpd)
headline["loo_se"] = float(loo.se)
headline["loo_p"] = float(loo.p)
headline["max_pareto_k"] = float(np.max(loo.pareto_k.values))
headline["n_pareto_k_gt_good_k"] = int((loo.pareto_k.values > loo.good_k).sum())
headline["good_k"] = float(loo.good_k)
with open(os.path.join(RESULTS, "headline_informative.json"), "w") as f:
    json.dump(headline, f, indent=2)
print(json.dumps(headline, indent=2))
