"""Pure-logic helpers for comparing the pooled and hierarchical house-price models.

Kept free of PyMC so they can be unit-tested quickly (see tests/test_cv_utils.py).
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def pooled_loglik(y, mu, sigma):
    """Pointwise log N(y | mu, sigma) for a (draws, obs) array of means.

    y: (obs,), mu: (draws, obs), sigma: (draws,). Returns (draws, obs).
    """
    y = np.asarray(y, dtype=float)
    mu = np.asarray(mu, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    return stats.norm.logpdf(y[None, :], loc=mu, scale=sigma[:, None])


def new_group_loglik(y, mu, sigma, tau):
    """Pointwise held-out log density for houses in a neighborhood the model never saw.

    The unseen neighborhood's intercept u ~ Normal(0, tau) is integrated out analytically:
        ∫ N(y | mu + u, sigma) N(u | 0, tau) du = N(y | mu, sqrt(sigma² + tau²)).
    This is the *pointwise* marginal (each held-out house scored on its own), which is
    what pointwise ELPD needs.

    y: (obs,), mu: (draws, obs) population-level mean, sigma, tau: (draws,).
    Returns (draws, obs).
    """
    sigma = np.asarray(sigma, dtype=float)
    tau = np.asarray(tau, dtype=float)
    return pooled_loglik(y, mu, np.sqrt(sigma**2 + tau**2))


def heldout_loglik(y, mu, sigma, tau=None, effect=None, seen=None):
    """Held-out pointwise log density, routing each test house by whether its
    neighborhood had any training data.

    - pooled model (effect is None): N(y | mu, sigma)
    - neighborhood seen in training: N(y | mu + effect, sigma), effect = posterior draws
    - neighborhood NOT seen in training: integrate the unknown effect out analytically,
      N(y | mu, sqrt(sigma² + tau²)) — never reuse a prior-only effect draw as if fitted.

    y: (obs,), mu/effect: (draws, obs), sigma/tau: (draws,), seen: (obs,) bool.
    """
    if effect is None:
        return pooled_loglik(y, mu, sigma)
    seen = np.asarray(seen, dtype=bool)
    out = pooled_loglik(y, np.asarray(mu) + np.asarray(effect), sigma)
    if (~seen).any():
        if tau is None:
            raise ValueError("tau (between-group SD draws) is required for unseen groups")
        out[:, ~seen] = new_group_loglik(np.asarray(y)[~seen], np.asarray(mu)[:, ~seen], sigma, tau)
    return out


def make_group_folds(groups, k: int, seed: int) -> np.ndarray:
    """Assign whole groups (neighborhoods) to k folds, 1-based, deterministically.

    Groups are shuffled with ``seed`` and dealt round-robin, so each fold gets
    floor(G/k) or ceil(G/k) groups and no group is ever split across folds.
    """
    groups = np.asarray(groups)
    levels = np.unique(groups)
    if k > levels.size:
        raise ValueError(f"k={k} folds but only {levels.size} groups")
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(levels)
    fold_of_level = {lvl: (i % k) + 1 for i, lvl in enumerate(shuffled)}
    return np.array([fold_of_level[g] for g in groups], dtype=int)


def _only_var(ds, group_name):
    names = list(ds.data_vars)
    if len(names) != 1:
        raise ValueError(f"expected exactly one variable in {group_name}, found {names}")
    return ds[names[0]]


def assert_comparable(idatas: dict) -> None:
    """Refuse to compare ELPDs unless every model scored the *same* observations.

    ELPD differences are only meaningful when every model is evaluated on identical
    data on the identical outcome scale (log-price vs. price would need a Jacobian
    correction). Checks: log_likelihood present, same N, same observed values.
    """
    ref_name, ref_y = None, None
    for name, idata in idatas.items():
        children = set(getattr(idata, "children", {}) or {})
        if not children:  # arviz InferenceData fallback
            children = set(idata.groups()) if callable(getattr(idata, "groups", None)) else set()
        if "log_likelihood" not in children:
            raise ValueError(
                f"model '{name}' has no log_likelihood group — run "
                "pm.compute_log_likelihood(idata, model=model) after sampling"
            )
        if "observed_data" not in children:
            raise ValueError(f"model '{name}' has no observed_data group")
        y = np.asarray(_only_var(idata["observed_data"], "observed_data").values, dtype=float).ravel()
        if ref_y is None:
            ref_name, ref_y = name, y
            continue
        if y.shape != ref_y.shape:
            raise ValueError(
                f"models '{ref_name}' and '{name}' have a different number of observations "
                f"({ref_y.size} vs {y.size}); ELPDs are not comparable"
            )
        if not np.allclose(y, ref_y):
            raise ValueError(
                f"models '{ref_name}' and '{name}' have different observed values "
                "(different rows, order, or outcome scale); ELPDs are not comparable"
            )
