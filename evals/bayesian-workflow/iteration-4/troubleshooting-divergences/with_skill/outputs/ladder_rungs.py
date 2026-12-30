"""Do the cheaper rungs of the escalation ladder fix a funnel? (SYNTHETIC data)

Tests, on the CENTERED model from demo_model.py, over the same 10 seeds as the
main sweep:
  rung 2: PyMC NUTS with init="jitter+adapt_diag_grad" (nutpie ignores init)
  rung 3: sample longer -- 3x tune, 4x draws (nutpie, low-rank)
Pathfinder warm-start (rung 4) is not tested here.
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pymc as pm

from demo_model import RANDOM_SEED, centered_model, summarise

warnings.filterwarnings("ignore")
RES = Path(__file__).parent / "results"
RES.mkdir(exist_ok=True)
SEEDS = [RANDOM_SEED + k for k in range(10)]
model = centered_model()

rows = []
for s in SEEDS:
    with model:
        a = pm.sample(nuts_sampler="pymc", init="jitter+adapt_diag_grad", chains=4,
                      draws=1000, tune=1000, random_seed=s, progressbar=False)
    rows.append({"rung": "2: pymc init=jitter+adapt_diag_grad (4x1000)", "seed": s, **summarise(a)})
    with model:
        b = pm.sample(nuts_sampler="nutpie", nuts_sampler_kwargs={"low_rank_modified_mass_matrix": True},
                      chains=4, draws=4000, tune=3000, random_seed=s, progressbar=False)
    rows.append({"rung": "3: longer, nutpie low-rank (tune 3000, 4x4000)", "seed": s, **summarise(b)})

df = pd.DataFrame(rows)
df.to_csv(RES / "ladder_rungs_per_seed.csv", index=False)
g = df.groupby("rung", sort=False)
table = pd.DataFrame({
    "div % median [min,max]": g["div_pct"].agg(lambda x: f"{x.median():.2f} [{x.min():.2f}, {x.max():.2f}]"),
    "fits R-hat>1.01": g["rhat_max"].agg(lambda x: f"{(x > 1.01).sum()}/{len(x)}"),
    "worst R-hat": g["rhat_max"].max().round(3),
    "min ESS_bulk tau": g["ess_bulk_tau"].min().round(0),
    "P(tau<1) mean [min,max]": g["p_tau_lt_1"].agg(lambda x: f"{x.mean():.3f} [{x.min():.3f}, {x.max():.3f}]"),
    "P(tau<1) se across seeds": g["p_tau_lt_1"].agg(lambda x: round(x.std(ddof=1) / np.sqrt(len(x)), 3)),
})
table.to_csv(RES / "ladder_rungs_summary.csv")
with pd.option_context("display.width", 250, "display.max_columns", 20):
    print(table)
