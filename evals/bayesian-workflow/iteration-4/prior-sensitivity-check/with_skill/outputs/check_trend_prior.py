"""Reviewer follow-up: the secular-trend prior N(0, 0.1)/yr is load-bearing (the program
step and the trend trade off), so vary it. Refits with trend ~ N(0, 1)/yr (very vague)
under the informative, weakly informative and skeptical effect priors, and recomputes
the 'effect prior removed' estimate, prior share and skeptic tipping points.
"""

import json
import os

import arviz_stats as azs
import numpy as np
import pandas as pd
import pymc as pm
from scipy import stats

from helpers import decision_summary, likelihood_from_posterior, normal_update
from model import EFFECT_PRIORS, build_model

RANDOM_SEED = sum(map(ord, "safety-program-trend-prior-check"))
rng = np.random.default_rng(RANDOM_SEED)
RESULTS = "safety-program"
TREND_SIGMA_WIDE = 1.0

df = pd.read_csv("data/injuries.csv")
rows = {}
for name in ["informative", "weakly_informative", "skeptical"]:
    model = build_model(df, EFFECT_PRIORS[name], trend_sigma=TREND_SIGMA_WIDE)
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
    res = decision_summary(idt.posterior["log_rr"].values)
    res.update(
        converged=not has_errors,
        n_divergences=int(idt.sample_stats["diverging"].sum()),
        trend_mean=float(idt.posterior["trend"].mean()),
        trend_sd=float(idt.posterior["trend"].std()),
        corr_log_rr_trend=float(
            np.corrcoef(idt.posterior["log_rr"].values.ravel(), idt.posterior["trend"].values.ravel())[0, 1]
        ),
    )
    rows[name] = res
    print(name, {k: res[k] for k in ("rr_median", "rr_eti89", "p_rr_lt_1", "p_rr_lt_0.9", "p_rr_lt_0.8", "trend_mean", "converged")})

w, wspec = rows["weakly_informative"], EFFECT_PRIORS["weakly_informative"]
like_mu, like_sd = likelihood_from_posterior(w["log_rr_mean"], w["log_rr_sd"], wspec["mu"], wspec["sigma"])
ispec = EFFECT_PRIORS["informative"]
share = (1 / ispec["sigma"] ** 2) / (1 / ispec["sigma"] ** 2 + 1 / like_sd**2)
grid = np.geomspace(0.005, 5.0, 6000)
mu, sd = normal_update(0.0, grid, like_mu, like_sd)
p1 = stats.norm.cdf(0, mu, sd)
tip = {
    f"skeptic_sd_needed_for_P_rr_lt_1_ge_{t}": (float(grid[p1 >= t][0]) if (p1 >= t).any() else None)
    for t in (0.90, 0.95)
}
tip["max_attainable_P_rr_lt_1_skeptic_centred_at_1"] = float(p1.max())
out = {
    "trend_prior": f"Normal(0, {TREND_SIGMA_WIDE}) per year (main analysis: Normal(0, 0.1))",
    "refits": rows,
    "effect_prior_removed_estimate": {
        "log_rr_mean": like_mu,
        "log_rr_se": like_sd,
        "rr": float(np.exp(like_mu)),
        "rr_approx_eti89": [float(np.exp(like_mu + like_sd * stats.norm.ppf(q))) for q in (0.055, 0.945)],
    },
    "informative_prior_share_of_precision": float(share),
    "tipping_points": tip,
}
with open(os.path.join(RESULTS, "trend_prior_check.json"), "w") as f:
    json.dump(out, f, indent=2)
print(json.dumps({k: v for k, v in out.items() if k != "refits"}, indent=2))
