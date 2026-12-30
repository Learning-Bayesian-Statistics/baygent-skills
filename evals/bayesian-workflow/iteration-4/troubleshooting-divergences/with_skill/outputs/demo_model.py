"""SYNTHETIC data + the two model parameterizations shared by the demo scripts.

Eight-schools-style: J=8 groups, each observed once with a known standard
error (9-18), small true between-group SD (tau=3). Nothing here comes from the
user's model.
"""

import arviz_stats as azs
import numpy as np
import pymc as pm

RANDOM_SEED = sum(map(ord, "lbs-divergence-demo"))
# ---------------------------------------------------------------- 1. data
DATA_SEED = sum(map(ord, "lbs-divergence-demo-data"))
data_rng = np.random.default_rng(DATA_SEED)
J = 8
sigma = data_rng.uniform(9, 18, size=J)  # known SE of each group's estimate
MU_TRUE, TAU_TRUE = 5.0, 3.0  # small between-group SD relative to the noise
theta_true = data_rng.normal(MU_TRUE, TAU_TRUE, size=J)
y = data_rng.normal(theta_true, sigma)
coords = {"group": np.arange(J)}


def centered_model():
    """The kind of model that produces the user's symptoms."""
    with pm.Model(coords=coords) as m:
        mu = pm.Normal("mu", 0, 10)  # population mean; data are on a ~10-unit scale
        # HalfCauchy: the common default that SKILL.md warns about (heavy tail,
        # mass near 0) -- kept here on purpose to reproduce the problem
        tau = pm.HalfCauchy("tau", 5)
        theta = pm.Normal("theta", mu, tau, dims="group")  # CENTERED
        pm.Normal("y", theta, sigma, observed=y, dims="group")
    return m


def noncentered_model():
    """Same priors and likelihood -- only the parameterization changes."""
    with pm.Model(coords=coords) as m:
        mu = pm.Normal("mu", 0, 10)
        tau = pm.HalfCauchy("tau", 5)  # unchanged, to isolate the parameterization effect
        theta_raw = pm.Normal("theta_raw", 0, 1, dims="group")
        theta = pm.Deterministic("theta", mu + tau * theta_raw, dims="group")
        pm.Normal("y", theta, sigma, observed=y, dims="group")
    return m




def _ds(x):
    """DataTree/Dataset-agnostic: return the posterior Dataset of a diagnostic."""
    x = getattr(x, "ds", x)
    if "posterior" in getattr(x, "children", {}):
        x = x["posterior"].ds
    return x


def summarise(idata):
    post = idata["posterior"]
    div = int(idata["sample_stats"]["diverging"].sum())
    per_chain = idata["sample_stats"]["diverging"].sum("draw").values
    rh = _ds(azs.rhat(idata, var_names=["mu", "tau", "theta"]))
    eb = _ds(azs.ess(idata, var_names=["tau"], method="bulk"))
    et = _ds(azs.ess(idata, var_names=["tau"], method="tail"))
    tau = post["tau"].values.ravel()
    return {
        "divergences": div,
        "div_pct": 100.0 * div / idata["sample_stats"]["diverging"].size,
        "max_div_one_chain": int(per_chain.max()),
        "rhat_max": float(max(float(rh[v].max()) for v in rh.data_vars)),
        "ess_bulk_tau": float(eb["tau"]),
        "ess_tail_tau": float(et["tau"]),
        "tau_q05": float(np.quantile(tau, 0.05)),
        "p_tau_lt_1": float((tau < 1).mean()),
    }
