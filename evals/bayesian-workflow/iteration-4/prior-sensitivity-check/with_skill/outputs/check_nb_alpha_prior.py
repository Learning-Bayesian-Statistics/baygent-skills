"""Follow-up on the harness flag: does the NegBinomial-dispersion prior move the rate ratio?

Refits the main model (informative effect prior) with a much wider nb_alpha prior,
Gamma(2, 0.02) (mean 100, allows near-Poisson), and compares the rate ratio.
"""

import json
import os

import arviz_stats as azs
import numpy as np
import pandas as pd
import pymc as pm

from helpers import decision_summary
from model import EFFECT_PRIORS, build_model

RANDOM_SEED = sum(map(ord, "safety-program-nb-alpha-check"))
rng = np.random.default_rng(RANDOM_SEED)
RESULTS = "safety-program"

df = pd.read_csv("data/injuries.csv")
model = build_model(df, EFFECT_PRIORS["informative"], nb_alpha_prior=(2.0, 0.02))
with model:
    idt = pm.sample(
        nuts_sampler="nutpie",
        nuts_sampler_kwargs={"low_rank_modified_mass_matrix": True},
        chains=4,
        draws=1000,
        tune=1000,
        random_seed=rng,
        progressbar=False,
    )
has_errors = azs.diagnose(idt, show_diagnostics=False)
wide = decision_summary(idt.posterior["log_rr"].values)
base = json.load(open(os.path.join(RESULTS, "headline_informative.json")))
out = {
    "nb_alpha_prior_wide": "Gamma(2, 0.02)",
    "converged": not has_errors,
    "n_divergences": int(idt.sample_stats["diverging"].sum()),
    "nb_alpha_posterior_median_wide": float(idt.posterior["nb_alpha"].median()),
    "rr_median_base": base["rr_median"],
    "rr_median_wide": wide["rr_median"],
    "rr_eti89_base": base["rr_eti89"],
    "rr_eti89_wide": wide["rr_eti89"],
    "p_rr_lt_1_base": base["p_rr_lt_1"],
    "p_rr_lt_1_wide": wide["p_rr_lt_1"],
    "p_rr_lt_0.9_base": base["p_rr_lt_0.9"],
    "p_rr_lt_0.9_wide": wide["p_rr_lt_0.9"],
}
with open(os.path.join(RESULTS, "nb_alpha_prior_check.json"), "w") as f:
    json.dump(out, f, indent=2)
print(json.dumps(out, indent=2))
