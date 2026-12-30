"""Fit one specification on the TRAINING set and save its InferenceData.

usage: python 03_fit.py linear|logtenure
Output: churn-logistic/<spec>/inference_data.nc (+ model_graph.png)
"""

import sys
import time
import warnings

import pymc as pm

from config import RESULTS, rng_for
from model import build_model, design, fit_standardizer, load_split

warnings.filterwarnings("ignore", category=FutureWarning)

spec = sys.argv[1]
out = RESULTS / spec
out.mkdir(exist_ok=True)


def save(idata, path):
    """zlib-compressed NetCDF; posterior-predictive 0/1 draws stored as int8."""
    if "posterior_predictive" in idata.children:
        idata["posterior_predictive"] = idata["posterior_predictive"].to_dataset().astype("int8")
    enc = {
        f"/{g}": {v: {"zlib": True, "complevel": 4} for v in idata[g].data_vars}
        for g in idata.children
        if len(idata[g].data_vars)
    }
    idata.to_netcdf(path, encoding=enc)


train, _ = load_split()
st = fit_standardizer(train, spec)
X, y, ids = design(train, st)
model = build_model(X, y, ids)
pm.model_to_graphviz(model).render(out / "model_graph", format="png", cleanup=True)

rng = rng_for(f"fit-{spec}")
with model:
    prior = pm.sample_prior_predictive(draws=500, var_names=["intercept", "beta", "churned"], random_seed=rng)
    t0 = time.time()
    # nutpie + low-rank mass-matrix adaptation; 4 chains explicitly for reproducibility.
    # churn_prob (4000-long Deterministic) is left out of the trace on purpose.
    idata = pm.sample(
        nuts_sampler="nutpie",
        nuts_sampler_kwargs={"low_rank_modified_mass_matrix": True},
        chains=4,
        draws=500,  # 2,000 draws total: plenty for 5 parameters, keeps the 4000-obs log-lik file small
        tune=1000,
        var_names=["intercept", "beta"],
        random_seed=rng,
    )
    print(f"sampling wall time: {time.time() - t0:.1f}s")
    save(idata, out / "inference_data.nc")  # save immediately after sampling

    idata["prior"] = prior["prior"]
    idata["prior_predictive"] = prior["prior_predictive"]
    pm.sample_posterior_predictive(idata, var_names=["churned"], extend_inferencedata=True, random_seed=rng)
    pm.compute_log_likelihood(idata, model=model)  # LOO-CV, LOO-PIT
    pm.stats.compute_log_prior(idata, model=model)  # prior sensitivity

save(idata, out / "inference_data.nc")
print(idata)
