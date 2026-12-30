"""Names the bayesian-workflow skill's Python snippets may assume.

`test_skill_snippets.py` runs every ```python block of the skill against a copy
of this namespace. A snippet that needs anything not defined here (or by an
earlier block of the same file) fails, which is the point: the docs must run.

Sampling is capped for speed (see `capped_sampling`), so convergence numbers
from these fixtures mean nothing.
"""

import contextlib
import os

import matplotlib

matplotlib.use("Agg")

import arviz as az  # noqa: E402
import arviz_plots as azp  # noqa: E402
import arviz_stats as azs  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pymc as pm  # noqa: E402
import pytensor.tensor as pt  # noqa: E402

RANDOM_SEED = sum(map(ord, "snippet-prelude"))
rng = np.random.default_rng(RANDOM_SEED)

# --- data -------------------------------------------------------------------
n_obs, n_groups, D = 60, 4, 6
group_id = np.repeat(np.arange(n_groups), n_obs // n_groups)
group_idx = group_id
X = rng.normal(size=(n_obs, D))
x = np.linspace(0, 1, n_obs)
x_obs = x
y = 1.0 + 0.8 * X[:, 0] + 0.3 * group_id + rng.normal(0, 0.5, n_obs)
y_obs = y
df = pd.DataFrame({"y": y, "x": x, "group": group_id})
predictor_names = [f"x{j}" for j in range(D)]
features = predictor_names
y_mean, y_std = float(y.mean()), float(y.std())
plausible_min, plausible_max = -10.0, 10.0
k = 2
X_new = rng.normal(size=(5, D))
x_new = np.linspace(1.0, 1.2, 5)
group_idx_new = np.array([0, 1, 2, 3, 0])
coords = {
    "obs": np.arange(n_obs),
    "group": np.arange(n_groups),
    "feature": predictor_names,
    "param": ["intercept", "slope"],
    "school": np.arange(3),
    "class": np.arange(6),
}
# Hierarchy fragments refer to these as already-defined scales and indices.
sigma_group = sigma_global = sigma_obs = sigma_school = sigma_student = 1.0
mu_global = 0.0
school_idx = np.repeat(np.arange(3), 2)
class_idx = np.repeat(np.arange(6), n_obs // 6)
data = y
# Classification fragments.
n_classes = 3
pred_probs = rng.dirichlet(np.ones(n_classes), size=n_obs)
actuals = rng.integers(0, n_classes, n_obs)
data_oos = pd.DataFrame({"season": np.repeat(["2024", "2025"], n_obs // 2)})


def evaluate(probs, observed):
    """Stand-in metric for the out-of-sample loop snippet."""
    return {"accuracy": float((probs.argmax(axis=1) == observed).mean())}


# Time-series fragments.
preds = rng.normal(size=(200, n_obs)).cumsum(axis=1)
results_dir = "results"


@contextlib.contextmanager
def capped_sampling():
    """Keep MCMC and predictive sampling tiny while snippets run."""
    real_sample = pm.sample
    real_prior = pm.sample_prior_predictive

    def sample(*args, **kwargs):
        kwargs["draws"] = min(kwargs.get("draws", 100), 100)
        kwargs["tune"] = min(kwargs.get("tune", 100), 100)
        kwargs["chains"] = 2
        kwargs.setdefault("progressbar", False)
        return real_sample(*args, **kwargs)

    def prior(*args, **kwargs):
        kwargs["draws"] = min(kwargs.get("draws", 50), 50)
        return real_prior(*args, **kwargs)

    pm.sample, pm.sample_prior_predictive = sample, prior
    try:
        yield
    finally:
        pm.sample, pm.sample_prior_predictive = real_sample, real_prior


def _without(idata, drop):
    """Copy of a fit without some groups (PyMC 5 InferenceData or PyMC 6 DataTree)."""
    if hasattr(idata, "groups") and callable(idata.groups):
        return az.InferenceData(**{g: getattr(idata, g) for g in idata.groups() if g not in drop})
    import xarray as xr

    return xr.DataTree.from_dict(
        {f"/{g}": idata[g].to_dataset() for g in idata.children if g not in drop}
    )


def _fit(name: str, complete: bool = True):
    """A small fitted model with every variable name the snippets inspect.

    ``complete`` adds the pointwise log-likelihood and log-prior, as the
    skill's template does right after sampling.
    """
    with pm.Model(coords=coords) as model:
        X_data = pm.Data("X", X, dims=("obs", "feature"))
        g = pm.Data("group_idx", group_id, dims="obs")
        param1 = pm.Normal("param1", 0, 1)
        param2 = pm.Normal("param2", 0, 1)
        intercept = pm.Normal("intercept", 0, 1)
        offset = pm.Normal("offset", 0, 1)
        beta = pm.Normal("beta", 0, 1, dims="feature")
        sigma = pm.HalfNormal("sigma", 1)
        # Non-centered group effects, named as in hierarchical.md.
        mu_global = pm.Normal("mu_global", 0, 1)
        sigma_global = pm.HalfNormal("sigma_global", 1)
        mu_raw = pm.Normal("mu_raw", 0, 1, dims="group")
        mu_group = pm.Deterministic("mu_group", mu_global + mu_raw * sigma_global, dims="group")
        mu = param1 + 0.1 * (param2 + intercept + offset) + pm.math.dot(X_data, beta) + mu_group[g]
        pm.Normal("y", mu, sigma, observed=y, shape=X_data.shape[0], dims="obs")
        with capped_sampling():
            idata = pm.sample(nuts_sampler="nutpie", random_seed=rng)
            prior = pm.sample_prior_predictive(random_seed=rng)
        if hasattr(idata, "extend"):
            idata.extend(prior)
        else:
            idata.update(prior)
        pm.sample_posterior_predictive(idata, extend_inferencedata=True, random_seed=rng, progressbar=False)
        if complete:
            pm.compute_log_likelihood(idata, model=model, progressbar=False)
            getattr(pm, "stats", pm).compute_log_prior(idata, model=model, progressbar=False)
    return model, idata


def build() -> dict:
    """Return the namespace snippets start from (fits run once per session)."""
    os.makedirs(results_dir, exist_ok=True)
    model, idata = _fit("main")
    m1, idata_1 = _fit("m1", complete=False)
    m2, idata_2 = _fit("m2", complete=False)
    m3, idata_3 = _fit("m3", complete=False)
    namespace = {k: v for k, v in globals().items() if not k.startswith("_") and k != "build"}
    namespace.update(
        model=model,
        idata=idata,
        idata_fresh=_without(idata, {"log_likelihood", "log_prior"}),
        m1=m1,
        m2=m2,
        m3=m3,
        idata_1=idata_1,
        idata_2=idata_2,
        idata_3=idata_3,
        models={"m1": idata_1, "m2": idata_2, "m3": idata_3},
    )
    return namespace
