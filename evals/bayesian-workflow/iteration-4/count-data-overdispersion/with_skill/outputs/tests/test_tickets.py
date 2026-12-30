"""Tests for the pure logic in tickets.py (written before the implementation)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import tickets as tk  # noqa: E402


# ---------------------------------------------------------------- day-of-week mapping
def test_dow_labels_start_monday():
    assert tk.DOW_LABELS == ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def test_dow_index_matches_calendar():
    # 2026-04-06 is a Monday, 2026-04-12 a Sunday.
    dates = pd.date_range("2026-04-06", periods=7, freq="D")
    idx = tk.dow_index(dates)
    np.testing.assert_array_equal(idx, np.arange(7))
    assert [tk.DOW_LABELS[i] for i in idx] == [d.strftime("%a") for d in dates]


# ---------------------------------------------------------------- simulator invariants
@pytest.fixture(scope="module")
def sim():
    return tk.simulate_tickets(seed=123)


def test_simulator_shape_and_columns(sim):
    df, truth = sim
    assert len(df) == 180
    assert list(df.columns) == ["date", "day_of_week", "release", "tickets"]
    assert df["date"].is_monotonic_increasing
    assert (df["date"].diff().dropna() == pd.Timedelta(days=1)).all()


def test_simulator_counts_are_nonnegative_ints(sim):
    df, _ = sim
    assert np.issubdtype(df["tickets"].dtype, np.integer)
    assert (df["tickets"] >= 0).all()
    assert set(df["release"].unique()) <= {0, 1}


def test_simulator_day_of_week_column_is_consistent(sim):
    df, _ = sim
    assert (df["day_of_week"] == pd.to_datetime(df["date"]).dt.strftime("%a")).all()


def test_releases_only_on_weekdays(sim):
    df, _ = sim
    rel_days = df.loc[df["release"] == 1, "day_of_week"]
    assert not rel_days.isin(["Sat", "Sun"]).any()
    assert 10 <= len(rel_days) <= 20


def test_simulator_is_reproducible():
    a, _ = tk.simulate_tickets(seed=7)
    b, _ = tk.simulate_tickets(seed=7)
    c, _ = tk.simulate_tickets(seed=8)
    pd.testing.assert_frame_equal(a, b)
    assert not a["tickets"].equals(c["tickets"])


def test_truth_records_hidden_structure(sim):
    df, truth = sim
    for key in ["intercept", "dow_effect", "beta_release", "beta_post_release",
                "trend_per_180_days", "nb_alpha", "incident_dates"]:
        assert key in truth
    assert len(truth["dow_effect"]) == 7
    assert abs(sum(truth["dow_effect"].values())) < 1e-9  # sums to zero, like ZeroSumNormal
    # incidents are not on release days (so they are genuinely unexplained by `release`)
    inc = pd.to_datetime(truth["incident_dates"])
    assert not df.loc[pd.to_datetime(df["date"]).isin(inc), "release"].any()


def test_simulator_matches_user_description(sim):
    df, _ = sim
    y = df["tickets"]
    # "most days have 5-15 tickets"
    assert ((y >= 5) & (y <= 15)).mean() > 0.5
    # "some days spike to 40+"
    assert (y >= 40).sum() >= 3
    # "variance larger than the mean"
    assert y.var() > 2 * y.mean()


# ---------------------------------------------------------------- feature engineering
def test_add_features_post_release_is_previous_day_release():
    df = pd.DataFrame(
        {
            "date": pd.date_range("2026-04-06", periods=6, freq="D"),
            "day_of_week": ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat"],
            "release": [0, 1, 0, 1, 1, 0],
            "tickets": [1, 2, 3, 4, 5, 6],
        }
    )
    out = tk.add_features(df)
    np.testing.assert_array_equal(out["post_release"], [0, 0, 1, 0, 1, 1])
    np.testing.assert_array_equal(out["dow_idx"], [0, 1, 2, 3, 4, 5])
    # time standardised over the observed window
    assert abs(out["time_std"].mean()) < 1e-12
    assert abs(out["time_std"].std(ddof=0) - 1) < 1e-12
    # does not mutate the input
    assert "post_release" not in df.columns


def test_time_std_scaling_roundtrip():
    df, _ = tk.simulate_tickets(seed=1)
    out = tk.add_features(df)
    t_mean, t_sd = tk.time_scaling(len(df))
    np.testing.assert_allclose(out["time_std"], (np.arange(len(df)) - t_mean) / t_sd)


# ---------------------------------------------------------------- predictive probabilities
def test_nb_prob_at_least_matches_monte_carlo():
    rng = np.random.default_rng(0)
    mu, alpha, k = 12.0, 4.0, 20
    # PyMC's NB(mu, alpha) == numpy negative_binomial(n=alpha, p=alpha/(alpha+mu))
    draws = rng.negative_binomial(alpha, alpha / (alpha + mu), size=400_000)
    p_mc = (draws >= k).mean()
    p = tk.nb_prob_at_least(np.array([mu]), np.array([alpha]), k)
    assert abs(p - p_mc) < 3e-3


def test_nb_prob_at_least_averages_over_draws_not_median():
    # Two posterior draws: the predictive probability is the MEAN of per-draw probabilities.
    mu = np.array([5.0, 40.0])
    alpha = np.array([10.0, 10.0])
    per_draw = [tk.nb_prob_at_least(mu[[i]], alpha[[i]], 30) for i in range(2)]
    assert tk.nb_prob_at_least(mu, alpha, 30) == pytest.approx(np.mean(per_draw))


def test_nb_prob_at_least_k_zero_is_one():
    assert tk.nb_prob_at_least(np.array([3.0]), np.array([2.0]), 0) == pytest.approx(1.0)


def test_poisson_limit():
    from scipy import stats

    p = tk.nb_prob_at_least(np.array([10.0]), np.array([1e7]), 15)
    assert p == pytest.approx(stats.poisson(10).sf(14), rel=1e-3)


# ---------------------------------------------------------------- scenario grid
def test_scenario_grid_covers_dow_by_release():
    grid = tk.scenario_grid(time_std=1.5)
    assert len(grid) == 14
    assert set(zip(grid["dow_idx"], grid["release"])) == {(d, r) for d in range(7) for r in (0, 1)}
    assert (grid["post_release"] == 0).all()
    assert (grid["time_std"] == 1.5).all()
    assert (grid["day_of_week"] == [tk.DOW_LABELS[i] for i in grid["dow_idx"]]).all()


# ---------------------------------------------------------------- model builders
@pytest.mark.parametrize(
    "kind, expected",
    [
        ("poisson", {"intercept", "dow_effect", "beta_release"}),
        ("negbin", {"intercept", "dow_effect", "beta_release", "overdispersion"}),
        (
            "negbin_ext",
            {"intercept", "dow_effect", "beta_release", "overdispersion",
             "beta_post_release", "beta_trend"},
        ),
    ],
)
def test_build_model_free_rvs(kind, expected):
    df, _ = tk.simulate_tickets(seed=3)
    model = tk.build_model(tk.add_features(df), kind)
    assert {rv.name for rv in model.free_RVs} == expected
    assert [rv.name for rv in model.observed_RVs] == ["tickets"]
    assert list(model.coords["dow"]) == tk.DOW_LABELS
    assert len(model.coords["day"]) == len(df)
    # no variable may be called `alpha` (arviz-plots psense plots crash on it)
    assert "alpha" not in model.named_vars


def test_build_model_rejects_unknown_kind():
    df, _ = tk.simulate_tickets(seed=3)
    with pytest.raises(ValueError):
        tk.build_model(tk.add_features(df), "zip")


def test_model_accepts_scenario_data():
    import pymc as pm

    df, _ = tk.simulate_tickets(seed=3)
    model = tk.build_model(tk.add_features(df), "negbin_ext")
    grid = tk.scenario_grid(time_std=0.0)
    with model:
        tk.set_scenario_data(model, grid)
        draws = pm.draw(model["tickets"], draws=5, random_seed=1)
    assert draws.shape == (5, len(grid))


def test_set_scenario_data_applies_day_labels():
    df, _ = tk.simulate_tickets(seed=3)
    model = tk.build_model(tk.add_features(df), "negbin")
    grid = tk.scenario_grid(time_std=0.0)
    labels = [f"s{i}" for i in range(len(grid))]
    with model:
        tk.set_scenario_data(model, grid, day_labels=labels)
    assert list(model.coords["day"]) == labels
