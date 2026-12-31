"""Prior predictive check: compare the generic Normal(0, 1.5) coefficient prior with
Normal(0, 1) before fitting anything. Uses the training design matrix (predictors only;
the outcome plays no role in the prior predictive).

For a binary outcome, `plot_ppc_dist` collapses to a flat 0/1 line, so the informative
views are (a) the prior predictive churn RATE per simulated dataset (`plot_ppc_tstat`,
t_stat="mean") and (b) the pooled distribution of per-customer churn probabilities.
"""

import json
import warnings

import arviz_plots as azp
import numpy as np
import pymc as pm

from config import RESULTS, rng_for
from model import build_model, design, fit_standardizer, load_split

warnings.filterwarnings("ignore", category=UserWarning)

train, _ = load_split()
results = {}
for spec in ["linear", "logtenure"]:
    st = fit_standardizer(train, spec)
    X, y, ids = design(train, st)
    for beta_sd in [1.5, 1.0]:
        rng = rng_for(f"prior-pred-{spec}-{beta_sd}")
        with build_model(X, y, ids, beta_sd=beta_sd):
            prior = pm.sample_prior_predictive(draws=500, random_seed=rng)
        p = prior.prior["churn_prob"]  # (chain, draw, customer)
        rate = prior.prior_predictive["churned"].mean("customer")
        extreme = ((p < 0.01) | (p > 0.99)).mean("customer")  # share of near-deterministic customers
        beta = prior.prior["beta"]
        res = {
            "churn_rate_q05_q50_q95": [float(v) for v in rate.quantile([0.05, 0.5, 0.95]).values],
            "mean_share_customers_p_lt1pct_or_gt99pct": float(extreme.mean()),
            "share_datasets_with_gt25pct_near_deterministic": float((extreme > 0.25).mean()),
            "share_datasets_rate_outside_2_80pct": float(((rate < 0.02) | (rate > 0.80)).mean()),
            "P_any_perSD_oddsratio_gt_20": float((np.abs(beta) > np.log(20)).any("feature").mean()),
        }
        results[f"{spec}|beta_sd={beta_sd}"] = res
        print(spec, beta_sd, json.dumps(res))

        tag = "" if beta_sd == 1.0 else "_wide"
        if spec == "linear":  # figures for the baseline spec (the logtenure picture is near-identical)
            pc = azp.plot_ppc_tstat(prior, group="prior_predictive", t_stat="mean")
            pc.savefig(RESULTS / f"prior_predictive{tag}.png")
            pc = azp.plot_dist(prior, group="prior", var_names=["churn_prob"],
                               sample_dims=["chain", "draw", "customer"], kind="hist")
            pc.savefig(RESULTS / f"prior_predictive_probs{tag}.png")

with open(RESULTS / "prior_predictive.json", "w") as fh:
    json.dump(results, fh, indent=2)
