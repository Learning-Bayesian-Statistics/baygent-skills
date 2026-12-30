"""Step 5: inference with nutpie (low-rank mass matrix), 4 chains, fixed seed.

Main model -> school-scores-hierarchical/inference_data.nc (saved right after sampling,
then re-saved with posterior predictive, log-likelihood and log-prior).
Comparison models -> school-scores-hierarchical/comparison/<name>.nc
"""

import os
import sys

import numpy as np
import pymc as pm

from models import complete_pooling, load_data, no_pooling, partial_pooling

RESULTS = "school-scores-hierarchical"
RANDOM_SEED = sum(map(ord, "school-scores-hierarchical-v1"))
CHAINS, DRAWS, TUNE = 4, 2000, 1000
os.makedirs(os.path.join(RESULTS, "comparison"), exist_ok=True)

df, idx, coords = load_data()


def fit(model, path, rng, log_prior=False):
    with model:
        idata = pm.sample(
            nuts_sampler="nutpie",
            nuts_sampler_kwargs={"low_rank_modified_mass_matrix": True},
            chains=CHAINS, draws=DRAWS, tune=TUNE,
            random_seed=rng, progressbar=False,
        )
        idata.to_netcdf(path)  # save immediately: late crashes must not cost the draws
        pm.sample_posterior_predictive(idata, extend_inferencedata=True, random_seed=rng)
        pm.compute_log_likelihood(idata, model=model)
        if log_prior:
            pm.stats.compute_log_prior(idata, model=model)
    idata.to_netcdf(path)
    n_div = int(idata["sample_stats"]["diverging"].sum())
    print(f"saved {path}  (divergences: {n_div})", file=sys.stderr)
    return idata


specs = {
    "main": (partial_pooling(df, idx, coords, "gamma"), os.path.join(RESULTS, "inference_data.nc"), True),
    "partial_pooling_halfnormal": (
        partial_pooling(df, idx, coords, "halfnormal"),
        os.path.join(RESULTS, "comparison", "partial_pooling_halfnormal.nc"), True),
    "complete_pooling": (complete_pooling(df, idx, coords),
                         os.path.join(RESULTS, "comparison", "complete_pooling.nc"), False),
    "no_pooling": (no_pooling(df, idx, coords), os.path.join(RESULTS, "comparison", "no_pooling.nc"), False),
}

which = sys.argv[1:] or list(specs)
for k, name in enumerate(specs):
    if name not in which:
        continue
    # one documented child seed per model so re-running one model reproduces it exactly
    rng = np.random.default_rng([RANDOM_SEED, k])
    model, path, lp = specs[name]
    fit(model, path, rng, log_prior=lp)

# model graph of the main model for the report
pm.model_to_graphviz(specs["main"][0]).render(
    os.path.join(RESULTS, "model_graph"), format="png", cleanup=True)
