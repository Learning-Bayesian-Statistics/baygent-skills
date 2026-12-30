"""Simulation-based calibration (SBC) of the main model + nutpie pipeline.

Why: on the one synthetic dataset the 89% ETIs missed the true mu and sigma_student.
The generator test shows that dataset is atypical (pooled within-school SD in the top
0.6% of seeds). SBC checks the other half of the claim -- that the inference pipeline
is calibrated when averaged over the prior -- independently of that one dataset.

Design: N_SIMS joint draws (theta*, y*) from the prior predictive of the SAME model
(same school design: 15 schools, sizes as in the data), refit each with nutpie
(low-rank mass matrix, 2 chains x 500 draws), record the PIT/rank of theta* in its
posterior. Correct pipeline => PIT ~ Uniform(0, 1) and 89% ETIs cover ~89%.
"""

import json
import os
import time
import warnings

import arviz_plots as azp
import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import nutpie  # noqa: E402
import pymc as pm  # noqa: E402
import xarray as xr  # noqa: E402
from scipy import stats  # noqa: E402

from models import load_data, partial_pooling  # noqa: E402

warnings.filterwarnings("ignore")
RESULTS = "school-scores-hierarchical"
SBC_SEED = sum(map(ord, "school-scores-sbc-v1"))
N_SIMS = 100
PARAMS = ["mu", "sigma_school", "sigma_student", "icc"]
rng = np.random.default_rng(SBC_SEED)

df, idx, coords = load_data()
model = partial_pooling(df, idx, coords, "gamma", y_as_data=True)
with model:
    prior = pm.sample_prior_predictive(draws=N_SIMS, random_seed=rng)
compiled = nutpie.compile_pymc_model(model)

pit = {p: [] for p in PARAMS + ["theta"]}
covered = {p: [] for p in PARAMS + ["theta"]}
n_div, t0 = [], time.time()
for i in range(N_SIMS):
    y_i = prior["prior_predictive"]["score"].isel(chain=0, draw=i).values
    tr = nutpie.sample(
        compiled.with_data(y_obs=y_i), chains=2, draws=500, tune=500,
        seed=int(rng.integers(2**31)), progress_bar=False, low_rank_modified_mass_matrix=True,
    )
    n_div.append(int(tr["sample_stats"]["diverging"].sum()))
    for p in PARAMS + ["theta"]:
        true = prior["prior"][p].isel(chain=0, draw=i).values
        draws = tr["posterior"][p].values.reshape(-1, *np.shape(true))  # (S, ...)
        # randomised PIT = P(draw < true) with uniform tie-breaking (no ties for continuous)
        p_i = (draws < true).mean(0)
        lo, hi = np.quantile(draws, [0.055, 0.945], axis=0)
        pit[p].extend(np.atleast_1d(p_i).tolist())
        covered[p].extend(np.atleast_1d((true >= lo) & (true <= hi)).tolist())
    if (i + 1) % 20 == 0:
        print(f"{i + 1}/{N_SIMS} fits, {time.time() - t0:.0f}s", flush=True)

res = {"n_sims": N_SIMS, "chains": 2, "draws_per_chain": 500, "seed": SBC_SEED,
       "total_divergences": int(np.sum(n_div)), "sims_with_divergences": int(np.sum(np.array(n_div) > 0)),
       "params": {}}
for p in PARAMS + ["theta"]:
    u = np.asarray(pit[p])
    cov = np.asarray(covered[p])
    se = np.sqrt(0.89 * 0.11 / cov.size)
    res["params"][p] = {
        "n": int(u.size),
        "coverage_89eti": float(cov.mean()),
        "coverage_mc_se": float(se),
        "ks_uniform_pvalue": float(stats.kstest(u, "uniform").pvalue),
        "chi2_10bins_pvalue": float(stats.chisquare(np.histogram(u, bins=10, range=(0, 1))[0]).pvalue),
    }
with open(os.path.join(RESULTS, "sbc_results.json"), "w") as f:
    json.dump(res, f, indent=2)
print(json.dumps(res, indent=2))

# PIT-ECDF (ArviZ) for the four hyperparameters
ds = xr.Dataset({p: ("sim", np.asarray(pit[p])) for p in PARAMS})
dt_sbc = xr.DataTree.from_dict({"prior_sbc": ds})
for p in PARAMS:
    pc = azp.plot_ecdf_pit(dt_sbc, var_names=[p], sample_dims=["sim"])
    pc.savefig(os.path.join(RESULTS, f"sbc_pit_ecdf_{p}.png"))
