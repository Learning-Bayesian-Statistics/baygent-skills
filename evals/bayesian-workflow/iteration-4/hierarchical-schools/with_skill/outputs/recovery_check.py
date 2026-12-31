"""Fixed-truth parameter recovery across many synthetic datasets.

The analysed dataset (seed 2592) is an atypical draw, so recovery on it alone says
little. Here the SAME generator (true mu=62, tau=5, sigma=10, same 15-school design)
is re-run with N_REP new seeds; each dataset is refit with the main model and we
record how often the 89% ETIs contain the generating values. Unlike SBC (which
averages over the prior), this checks behaviour at the specific truth used here.
Bayesian intervals need not have exactly 89% frequentist coverage at a fixed truth,
but with weakly informative priors they should be close.
"""

import json
import os
import warnings

import numpy as np
import nutpie

from models import load_data, partial_pooling
from school_utils import simulate_scores

warnings.filterwarnings("ignore")
RESULTS = "school-scores-hierarchical"
REC_SEED = sum(map(ord, "school-scores-recovery-v1"))
N_REP = 50
rng = np.random.default_rng(REC_SEED)

df, idx, coords = load_data()
compiled = nutpie.compile_pymc_model(partial_pooling(df, idx, coords, "gamma", y_as_data=True))

keys = {"mu": "mu", "sigma_school": "tau", "sigma_student": "sigma", "icc": "icc"}
cov = {k: [] for k in list(keys) + ["theta"]}
means = {k: [] for k in keys}
data_seeds = [int(s) for s in rng.choice(np.arange(10_000, 100_000), size=N_REP, replace=False)]
n_div = 0
for s in data_seeds:
    d, truth = simulate_scores(seed=s)
    assert (d["school"].to_numpy() == df["school"].to_numpy()).all()  # same design/order
    tr = nutpie.sample(compiled.with_data(y_obs=d["score"].to_numpy()), chains=2, draws=1000, tune=1000,
                       seed=int(rng.integers(2**31)), progress_bar=False, low_rank_modified_mass_matrix=True)
    n_div += int(tr["sample_stats"]["diverging"].sum())
    post = tr["posterior"]
    for k, tk in keys.items():
        x = post[k].values.ravel()
        lo, hi = np.quantile(x, [0.055, 0.945])
        cov[k].append(bool(lo <= truth[tk] <= hi))
        means[k].append(float(x.mean()))
    th = post["theta"].values.reshape(-1, 15)
    lo, hi = np.quantile(th, [0.055, 0.945], axis=0)
    true_th = np.array([truth["school_means"][c] for c in coords["school"]])
    cov["theta"].extend(((true_th >= lo) & (true_th <= hi)).tolist())

res = {"n_datasets": N_REP, "chains": 2, "draws_per_chain": 1000, "seed": REC_SEED,
       "total_divergences": n_div,
       "truth": {"mu": 62.0, "sigma_school": 5.0, "sigma_student": 10.0, "icc": 0.2},
       "coverage_89eti": {k: float(np.mean(v)) for k, v in cov.items()},
       "coverage_mc_se_per_param": float(np.sqrt(0.89 * 0.11 / N_REP)),
       "mean_of_posterior_means": {k: float(np.mean(v)) for k, v in means.items()},
       "note": "theta coverage pools 15 schools x N_REP datasets; schools within a dataset are not independent"}
with open(os.path.join(RESULTS, "recovery_results.json"), "w") as f:
    json.dump(res, f, indent=2)
print(json.dumps(res, indent=2))
