"""Tests for the pure-logic helpers used in the model comparison.

These guard the three silent-failure points of the comparison:
1. comparing ELPDs of models fitted to different data (or different outcome scales),
2. the held-out log-likelihood for a *new* neighborhood in the hierarchical model,
3. grouped folds that leak a neighborhood across train/test or differ between models.
"""

import os
import sys

import numpy as np
import pytest
import xarray as xr
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cv_utils import (  # noqa: E402
    assert_comparable,
    make_group_folds,
    new_group_loglik,
    pooled_loglik,
)


# ---------------------------------------------------------------------------
# 1. new_group_loglik: analytic marginal over an unseen group's intercept
# ---------------------------------------------------------------------------
def test_new_group_loglik_matches_monte_carlo_integration():
    """log ∫ N(y | mu + u, sigma) N(u | 0, tau) du == log N(y | mu, sqrt(sigma²+tau²))."""
    rng = np.random.default_rng(1)
    y, mu, sigma, tau = 13.1, 12.9, 0.18, 0.22
    u = rng.normal(0.0, tau, size=2_000_000)
    mc = np.log(np.mean(stats.norm.pdf(y, loc=mu + u, scale=sigma)))
    analytic = new_group_loglik(np.array([y]), np.array([[mu]]), np.array([sigma]), np.array([tau]))
    assert analytic.shape == (1, 1)
    assert abs(analytic[0, 0] - mc) < 5e-3


def test_new_group_loglik_broadcasts_draws_by_observations():
    rng = np.random.default_rng(2)
    n_draws, n_obs = 7, 5
    y = rng.normal(13, 0.3, n_obs)
    mu = rng.normal(13, 0.3, (n_draws, n_obs))
    sigma = rng.gamma(5, 0.04, n_draws)
    tau = rng.gamma(5, 0.04, n_draws)
    out = new_group_loglik(y, mu, sigma, tau)
    assert out.shape == (n_draws, n_obs)
    expected = stats.norm.logpdf(y[None, :], mu, np.sqrt(sigma**2 + tau**2)[:, None])
    np.testing.assert_allclose(out, expected)


def test_new_group_loglik_is_wider_than_pooled_when_tau_positive():
    """Integrating over an unknown group effect must widen the predictive density."""
    y = np.array([13.8])  # far from mu
    mu = np.array([[12.9]])
    sigma = np.array([0.18])
    far_new = new_group_loglik(y, mu, sigma, np.array([0.25]))
    far_pooled = pooled_loglik(y, mu, sigma)
    assert far_new[0, 0] > far_pooled[0, 0]  # heavier tails help a far observation
    near = np.array([12.9])
    assert new_group_loglik(near, mu, sigma, np.array([0.25]))[0, 0] < pooled_loglik(near, mu, sigma)[0, 0]


def test_new_group_loglik_reduces_to_pooled_when_tau_zero():
    y = np.array([12.5, 13.2])
    mu = np.array([[12.8, 13.0]])
    sigma = np.array([0.2])
    np.testing.assert_allclose(
        new_group_loglik(y, mu, sigma, np.array([0.0])), pooled_loglik(y, mu, sigma)
    )


# ---------------------------------------------------------------------------
# 2. make_group_folds: neighborhoods never split, deterministic, balanced-ish
# ---------------------------------------------------------------------------
def test_group_folds_never_split_a_group():
    groups = np.repeat(np.arange(20), np.arange(1, 21))  # imbalanced sizes 1..20
    folds = make_group_folds(groups, k=5, seed=3)
    for g in np.unique(groups):
        assert np.unique(folds[groups == g]).size == 1


def test_group_folds_cover_all_folds_one_based_and_deterministic():
    groups = np.repeat(np.arange(12), 3)
    f1 = make_group_folds(groups, k=4, seed=7)
    f2 = make_group_folds(groups, k=4, seed=7)
    np.testing.assert_array_equal(f1, f2)
    assert set(np.unique(f1)) == {1, 2, 3, 4}
    # each fold holds the same number of groups (12 groups / 4 folds)
    groups_per_fold = [np.unique(groups[f1 == k]).size for k in (1, 2, 3, 4)]
    assert groups_per_fold == [3, 3, 3, 3]


def test_group_folds_reject_more_folds_than_groups():
    with pytest.raises(ValueError):
        make_group_folds(np.array([0, 0, 1, 1]), k=3, seed=0)


# ---------------------------------------------------------------------------
# 3. assert_comparable: refuse to compare models fitted to different data
# ---------------------------------------------------------------------------
def _fake_idata(y, name="log_price"):
    obs = xr.Dataset({name: ("obs", np.asarray(y, dtype=float))}, coords={"obs": np.arange(len(y))})
    ll = xr.Dataset(
        {name: (("chain", "draw", "obs"), np.zeros((2, 3, len(y))))},
        coords={"obs": np.arange(len(y))},
    )
    return xr.DataTree.from_dict({"observed_data": obs, "log_likelihood": ll})


def test_assert_comparable_passes_on_identical_observations():
    y = [12.1, 13.0, 12.7]
    assert_comparable({"a": _fake_idata(y), "b": _fake_idata(y)})


def test_assert_comparable_rejects_different_outcome_scale():
    y = np.array([12.1, 13.0, 12.7])
    with pytest.raises(ValueError, match="observed"):
        assert_comparable({"log": _fake_idata(y), "raw": _fake_idata(np.exp(y))})


def test_assert_comparable_rejects_different_n():
    with pytest.raises(ValueError, match="observ"):
        assert_comparable({"a": _fake_idata([1.0, 2.0, 3.0]), "b": _fake_idata([1.0, 2.0])})


def test_assert_comparable_rejects_missing_log_likelihood():
    y = [12.1, 13.0]
    obs = xr.Dataset({"log_price": ("obs", np.asarray(y))})
    no_ll = xr.DataTree.from_dict({"observed_data": obs})
    with pytest.raises(ValueError, match="log_likelihood"):
        assert_comparable({"a": _fake_idata(y), "b": no_ll})


# ---------------------------------------------------------------------------
# 4. heldout_loglik: seen neighborhood -> use its posterior effect;
#    unseen neighborhood -> integrate the effect out (never reuse a stale effect)
# ---------------------------------------------------------------------------
def test_heldout_loglik_routes_seen_and_unseen_groups():
    from cv_utils import heldout_loglik

    rng = np.random.default_rng(5)
    n_draws = 6
    y = np.array([13.0, 12.6, 12.9])
    mu = rng.normal(12.9, 0.05, (n_draws, 3))
    sigma = rng.gamma(20, 0.008, n_draws)
    tau = rng.gamma(20, 0.012, n_draws)
    effect = rng.normal(0, 0.2, (n_draws, 3))  # posterior effect of each test obs's group
    seen = np.array([True, False, True])
    out = heldout_loglik(y, mu, sigma, tau=tau, effect=effect, seen=seen)
    assert out.shape == (n_draws, 3)
    np.testing.assert_allclose(out[:, 0], stats.norm.logpdf(y[0], mu[:, 0] + effect[:, 0], sigma))
    np.testing.assert_allclose(out[:, 2], stats.norm.logpdf(y[2], mu[:, 2] + effect[:, 2], sigma))
    np.testing.assert_allclose(
        out[:, 1], stats.norm.logpdf(y[1], mu[:, 1], np.sqrt(sigma**2 + tau**2))
    )


def test_heldout_loglik_pooled_model_ignores_groups():
    from cv_utils import heldout_loglik

    y = np.array([13.0, 12.6])
    mu = np.array([[12.9, 12.8], [12.95, 12.7]])
    sigma = np.array([0.2, 0.25])
    out = heldout_loglik(y, mu, sigma)
    np.testing.assert_allclose(out, pooled_loglik(y, mu, sigma))


def test_heldout_loglik_requires_tau_for_unseen_groups():
    from cv_utils import heldout_loglik

    with pytest.raises(ValueError):
        heldout_loglik(
            np.array([13.0]), np.array([[12.9]]), np.array([0.2]),
            effect=np.array([[0.1]]), seen=np.array([False]),
        )
