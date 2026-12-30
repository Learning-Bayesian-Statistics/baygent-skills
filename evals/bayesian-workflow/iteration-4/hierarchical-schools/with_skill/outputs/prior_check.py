"""Step 4: prior predictive check for the main model (run and inspect BEFORE fitting)."""

import json
import os

import arviz_plots as azp
import numpy as np
import pymc as pm

from models import load_data, partial_pooling

RESULTS = "school-scores-hierarchical"
RANDOM_SEED = sum(map(ord, "school-scores-hierarchical-v1"))
os.makedirs(RESULTS, exist_ok=True)

df, idx, coords = load_data()
model = partial_pooling(df, idx, coords, school_sd_prior="gamma")
rng = np.random.default_rng(RANDOM_SEED)

with model:
    prior = pm.sample_prior_predictive(draws=1000, random_seed=rng)

pc = azp.plot_ppc_dist(prior, group="prior_predictive")
pc.savefig(os.path.join(RESULTS, "prior_predictive.png"))

ypp = prior["prior_predictive"]["score"]  # (chain, draw, student)
school = df["school"].to_numpy()
# xarray groupby over students -> simulated school means per draw
ypp_school = ypp.assign_coords(school_lab=("student", school)).groupby("school_lab").mean()
sd_school_means = ypp_school.std(dim="school_lab")
pr = prior["prior"]

checks = {
    "n_prior_draws": int(ypp.sizes["draw"] * ypp.sizes["chain"]),
    "frac_scores_below_0": float((ypp < 0).mean()),
    "frac_scores_above_120": float((ypp > 120).mean()),
    "frac_scores_outside_0_120": float(((ypp < 0) | (ypp > 120)).mean()),
    "score_quantiles_1_50_99": np.round(np.quantile(ypp.values, [0.01, 0.5, 0.99]), 1).tolist(),
    "sd_of_school_means_quantiles_3_50_97": np.round(
        np.quantile(sd_school_means.values, [0.03, 0.5, 0.97]), 2).tolist(),
    "prior_icc_quantiles_3_25_50_75_97": np.round(
        np.quantile(pr["icc"].values, [0.03, 0.25, 0.5, 0.75, 0.97]), 3).tolist(),
    "observed": {
        "score_min_max": [float(df["score"].min()), float(df["score"].max())],
        "sd_of_school_means": float(df.groupby("school")["score"].mean().std()),
    },
}
with open(os.path.join(RESULTS, "prior_checks.json"), "w") as f:
    json.dump(checks, f, indent=2)
print(json.dumps(checks, indent=2))
