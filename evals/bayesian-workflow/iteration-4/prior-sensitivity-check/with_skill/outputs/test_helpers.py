"""Tests for the pure-logic helpers (written before helpers.py).

Run with:  <env-python> -m pytest -q test_helpers.py
"""

import numpy as np
import pytest
from scipy import stats

from helpers import (
    decision_summary,
    likelihood_from_posterior,
    normal_update,
    prior_data_conflict,
    simulate_injuries,
)

# ---------------------------------------------------------------- normal_update


def test_normal_update_equal_precision_gives_midpoint():
    mu, sd = normal_update(prior_mu=0.0, prior_sd=1.0, like_mu=2.0, like_sd=1.0)
    assert mu == pytest.approx(1.0)
    assert sd == pytest.approx(1 / np.sqrt(2))


def test_normal_update_flat_prior_returns_likelihood():
    mu, sd = normal_update(prior_mu=5.0, prior_sd=1e6, like_mu=-0.2, like_sd=0.05)
    assert mu == pytest.approx(-0.2, abs=1e-8)
    assert sd == pytest.approx(0.05, rel=1e-8)


def test_normal_update_vectorises_over_prior_grid():
    mus = np.array([0.0, -0.3])
    sds = np.array([0.1, 0.2])
    mu, sd = normal_update(mus, sds, like_mu=-0.15, like_sd=0.1)
    assert mu.shape == (2,) and sd.shape == (2,)


def test_likelihood_from_posterior_round_trips_normal_update():
    like_mu, like_sd = -0.17, 0.07
    post_mu, post_sd = normal_update(0.0, 0.5, like_mu, like_sd)
    rec_mu, rec_sd = likelihood_from_posterior(post_mu, post_sd, 0.0, 0.5)
    assert rec_mu == pytest.approx(like_mu)
    assert rec_sd == pytest.approx(like_sd)


def test_likelihood_from_posterior_rejects_posterior_wider_than_prior():
    with pytest.raises(ValueError):
        likelihood_from_posterior(0.0, 0.6, 0.0, 0.5)


# ------------------------------------------------------------- decision_summary


def test_decision_summary_degenerate_draws():
    out = decision_summary(np.full(1000, np.log(0.5)))
    assert out["rr_mean"] == pytest.approx(0.5)
    assert out["p_rr_lt_1"] == 1.0
    assert out["p_rr_lt_0.9"] == 1.0
    assert out["p_rr_lt_0.8"] == 1.0


def test_decision_summary_matches_normal_cdf():
    rng = np.random.default_rng(1)
    draws = rng.normal(np.log(0.9), 0.1, size=400_000)
    out = decision_summary(draws)
    assert out["p_rr_lt_1"] == pytest.approx(stats.norm.cdf(0, np.log(0.9), 0.1), abs=0.005)
    assert out["p_rr_lt_0.8"] == pytest.approx(
        stats.norm.cdf(np.log(0.8), np.log(0.9), 0.1), abs=0.005
    )
    # 89% equal-tailed interval on the RR scale
    lo, hi = out["rr_eti89"]
    assert lo == pytest.approx(np.exp(np.log(0.9) + 0.1 * stats.norm.ppf(0.055)), rel=0.01)
    assert hi == pytest.approx(np.exp(np.log(0.9) + 0.1 * stats.norm.ppf(0.945)), rel=0.01)
    # median of RR is exp(median of log RR); the mean is larger (Jensen)
    assert out["rr_median"] == pytest.approx(0.9, rel=0.01)
    assert out["rr_mean"] > out["rr_median"]


# ----------------------------------------------------------- prior_data_conflict


def test_prior_data_conflict_no_conflict_when_equal():
    z, p = prior_data_conflict(-0.29, 0.1, -0.29, 0.07)
    assert z == pytest.approx(0.0)
    assert p == pytest.approx(1.0)


def test_prior_data_conflict_two_sided_tail():
    z, p = prior_data_conflict(0.0, 0.3, 1.0, 0.4)  # predictive sd = 0.5
    assert z == pytest.approx(2.0)
    assert p == pytest.approx(2 * stats.norm.sf(2.0))


# ------------------------------------------------------------- simulate_injuries


@pytest.fixture(scope="module")
def sim():
    return simulate_injuries(np.random.default_rng(42))


def test_simulator_shapes_and_types(sim):
    df, truth = sim
    assert len(df) == 30 * 48
    assert df["factory"].nunique() == 30
    assert df["injuries"].dtype.kind == "i"
    assert (df["injuries"] >= 0).all()
    assert (df["employees"] > 0).all()
    assert set(df["month_of_year"].unique()) == set(range(1, 13))
    assert {"true_rate_ratio", "true_log_rr", "program_start_month"} <= set(truth)


def test_simulator_post_indicator_is_exactly_last_24_months(sim):
    df, truth = sim
    per_factory = df.groupby("factory")["post"].agg(["sum", "count"])
    assert (per_factory["sum"] == 24).all() and (per_factory["count"] == 48).all()
    first_post = df.loc[df["post"] == 1, "month_index"].min()
    last_pre = df.loc[df["post"] == 0, "month_index"].max()
    assert first_post == truth["program_start_month"] == last_pre + 1


def test_simulator_effect_recovered_with_huge_exposure():
    """With enormous exposure and no noise sources besides the program, the crude
    exposure-adjusted pre/post ratio must equal the true RR x trend factor."""
    df, truth = simulate_injuries(
        np.random.default_rng(7),
        employees_scale=5e5,
        sigma_factory=0.0,
        sigma_effect=0.0,
        season_amplitude=0.0,
        trend_per_year=0.0,
        nb_alpha=1e6,
    )
    rate = df.groupby("post").apply(lambda g: g["injuries"].sum() / g["employees"].sum())
    assert rate[1] / rate[0] == pytest.approx(truth["true_rate_ratio"], rel=0.01)


# ---------------------------------------------------------------- grid_posterior


def test_grid_posterior_matches_conjugate_for_normal_prior():
    from helpers import grid_posterior

    prior = stats.norm(np.log(0.75), 0.1)
    out = grid_posterior(prior.logpdf, like_mu=-0.2, like_sd=0.12)
    mu, sd = normal_update(np.log(0.75), 0.1, -0.2, 0.12)
    assert out["log_rr_mean"] == pytest.approx(mu, abs=1e-4)
    assert out["log_rr_sd"] == pytest.approx(sd, abs=1e-4)
    assert out["p_rr_lt_1"] == pytest.approx(stats.norm.cdf(0, mu, sd), abs=1e-4)
    assert out["rr_median"] == pytest.approx(np.exp(mu), abs=1e-3)


def test_grid_posterior_heavy_tailed_prior_lets_go_under_conflict():
    """A StudentT prior should pull less than a Normal prior of equal scale when the
    data sit far from the prior centre."""
    from helpers import grid_posterior

    normal = grid_posterior(stats.norm(0.0, 0.1).logpdf, like_mu=-0.6, like_sd=0.05)
    student = grid_posterior(stats.t(3, 0.0, 0.1).logpdf, like_mu=-0.6, like_sd=0.05)
    assert abs(student["log_rr_mean"] - (-0.6)) < abs(normal["log_rr_mean"] - (-0.6))
