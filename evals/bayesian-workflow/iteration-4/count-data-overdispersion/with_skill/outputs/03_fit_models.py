"""Step 2: fit the three models with nutpie (low-rank mass matrix, 4 chains, fixed seed).

Each InferenceData is saved immediately after sampling, then again after adding the
posterior predictive, pointwise log-likelihood (LOO, LOO-PIT) and log-prior (psense).
Usage: python 03_fit_models.py [poisson negbin negbin_ext]
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pymc as pm

import tickets as tk

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "support-tickets-negbin"

kinds = sys.argv[1:] or list(tk.MODEL_KINDS)
df = tk.add_features(pd.read_csv(HERE / "data" / "tickets.csv", parse_dates=["date"]))

for kind in kinds:
    out = RESULTS / kind
    out.mkdir(parents=True, exist_ok=True)
    seed = sum(map(ord, f"support-tickets-{kind}-v1"))
    rng = np.random.default_rng(seed)
    model = tk.build_model(df, kind)
    pm.model_to_graphviz(model).render(out / "model_graph", format="png", cleanup=True)

    t0 = time.time()
    with model:
        idata = pm.sample(
            nuts_sampler="nutpie",
            nuts_sampler_kwargs={"low_rank_modified_mass_matrix": True},
            draws=1000,
            tune=1000,
            chains=4,
            random_seed=rng,
        )
    elapsed = time.time() - t0
    idata.to_netcdf(out / "inference_data.nc")  # save before any post-processing

    with model:
        pm.sample_posterior_predictive(idata, extend_inferencedata=True, random_seed=rng)
        pm.compute_log_likelihood(idata, model=model)
        pm.stats.compute_log_prior(idata, model=model)
    idata.to_netcdf(out / "inference_data.nc")
    (out / "fit_info.txt").write_text(
        f"kind={kind}\nseed={seed}\nchains=4 draws=1000 tune=1000\n"
        f"sampler=nutpie low_rank_modified_mass_matrix=True\nwall_seconds={elapsed:.1f}\n"
    )
    print(f"{kind}: sampled in {elapsed:.1f}s -> {out / 'inference_data.nc'}")
