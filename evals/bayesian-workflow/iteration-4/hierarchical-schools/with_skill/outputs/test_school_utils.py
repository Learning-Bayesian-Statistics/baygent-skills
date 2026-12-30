"""Tests for the pure-logic helpers (written before the implementation).

Run with:  <env-python> -m pytest -q test_school_utils.py
"""

import numpy as np
import pandas as pd
import pytest

from school_utils import (
    SCHOOL_SIZES,
    conditional_school_mean,
    encode_schools,
    icc,
    shrinkage_factor,
    simulate_scores,
    school_summaries,
)


# ---------------------------------------------------------------- simulator
def test_design_matches_the_brief():
    sizes = np.asarray(SCHOOL_SIZES)
    assert sizes.size == 15
    assert sizes.sum() == 200
    assert sizes.min() == 5
    assert (sizes == 5).sum() >= 2  # "some schools only have 5 students"


def test_simulator_shape_and_determinism():
    df1, truth1 = simulate_scores(seed=123)
    df2, truth2 = simulate_scores(seed=123)
    pd.testing.assert_frame_equal(df1, df2)
    assert truth1 == truth2
    assert len(df1) == 200
    assert df1["school"].nunique() == 15
    counts = df1.groupby("school").size()
    assert sorted(counts.tolist()) == sorted(SCHOOL_SIZES)
    assert set(truth1) >= {"mu", "tau", "sigma", "icc", "school_means"}
    assert len(truth1["school_means"]) == 15


def test_simulator_different_seed_differs():
    df1, _ = simulate_scores(seed=1)
    df2, _ = simulate_scores(seed=2)
    assert not np.allclose(df1["score"].to_numpy(), df2["score"].to_numpy())


# ---------------------------------------------------------------- encoding
def test_encode_schools_round_trips_labels():
    labels = pd.Series(["S03", "S01", "S03", "S02", "S01"])
    idx, coords = encode_schools(labels)
    assert list(coords) == ["S01", "S02", "S03"]  # sorted, stable
    assert idx.dtype.kind == "i"
    # The alignment guard: coords[idx] must reproduce the original labels.
    assert list(np.asarray(coords)[idx]) == labels.tolist()


# ---------------------------------------------------------------- ICC
def test_icc_limits():
    assert icc(0.0, 10.0) == 0.0
    assert icc(5.0, 5.0) == pytest.approx(0.5)
    assert icc(6.0, 11.0) == pytest.approx(36 / (36 + 121))


def test_icc_vectorised():
    out = icc(np.array([0.0, 1.0, 3.0]), np.array([1.0, 1.0, 4.0]))
    np.testing.assert_allclose(out, [0.0, 0.5, 9 / 25])


# ---------------------------------------------------------------- shrinkage
def test_shrinkage_factor_formula_and_limits():
    # B_j = (sigma^2 / n_j) / (sigma^2 / n_j + tau^2)
    assert shrinkage_factor(n=5, tau=5.0, sigma=10.0) == pytest.approx(20 / 45)
    assert shrinkage_factor(n=30, tau=5.0, sigma=10.0) == pytest.approx((100 / 30) / (100 / 30 + 25))
    # Small schools shrink more than large ones
    assert shrinkage_factor(n=5, tau=5.0, sigma=10.0) > shrinkage_factor(n=30, tau=5.0, sigma=10.0)
    # tau -> 0 means complete pooling (B -> 1); tau -> inf means no pooling (B -> 0)
    assert shrinkage_factor(n=5, tau=1e-9, sigma=10.0) == pytest.approx(1.0)
    assert shrinkage_factor(n=5, tau=1e9, sigma=10.0) == pytest.approx(0.0, abs=1e-12)


def test_conditional_school_mean_is_precision_weighted():
    ybar, n, mu, tau, sigma = 80.0, 5, 65.0, 5.0, 10.0
    B = shrinkage_factor(n, tau, sigma)
    expected = B * mu + (1 - B) * ybar
    assert conditional_school_mean(ybar, n, mu, tau, sigma) == pytest.approx(expected)
    # Lies between the grand mean and the raw mean
    val = conditional_school_mean(ybar, n, mu, tau, sigma)
    assert mu < val < ybar


def test_conditional_school_mean_broadcasts_over_draws():
    # draws of (mu, tau, sigma) x schools -> (draws, schools)
    mu = np.array([60.0, 70.0])[:, None]
    tau = np.array([5.0, 5.0])[:, None]
    sigma = np.array([10.0, 10.0])[:, None]
    ybar = np.array([50.0, 80.0])[None, :]
    n = np.array([5, 30])[None, :]
    out = conditional_school_mean(ybar, n, mu, tau, sigma)
    assert out.shape == (2, 2)


# ---------------------------------------------------------------- summaries
def test_school_summaries():
    df = pd.DataFrame({"school": ["A", "A", "B", "B", "B"], "score": [1.0, 3.0, 2.0, 4.0, 6.0]})
    s = school_summaries(df)
    assert list(s.index) == ["A", "B"]
    assert s.loc["A", "n"] == 2 and s.loc["B", "n"] == 3
    assert s.loc["A", "mean"] == pytest.approx(2.0)
    assert s.loc["B", "mean"] == pytest.approx(4.0)
    assert s.loc["B", "sd"] == pytest.approx(2.0)


def test_helpers_broadcast_xarray_by_dim_name():
    import xarray as xr

    n = xr.DataArray([5, 30], dims="school")
    ybar = xr.DataArray([80.0, 50.0], dims="school")
    tau = xr.DataArray(np.full((2, 3), 5.0), dims=("chain", "draw"))
    sigma = xr.DataArray(np.full((2, 3), 10.0), dims=("chain", "draw"))
    mu = xr.DataArray(np.full((2, 3), 65.0), dims=("chain", "draw"))
    B = shrinkage_factor(n, tau, sigma)
    assert set(B.dims) == {"chain", "draw", "school"}
    np.testing.assert_allclose(B.isel(chain=0, draw=0).values, [20 / 45, (100 / 30) / (100 / 30 + 25)])
    m = conditional_school_mean(ybar, n, mu, tau, sigma)
    assert set(m.dims) == {"chain", "draw", "school"}
    assert icc(tau, sigma).dims == ("chain", "draw")


def test_simulator_is_unbiased_across_seeds():
    """Statistical check of the generator: across many seeds the pooled within-school SD
    averages TRUE_SIGMA and the realised school means average TRUE_MU / spread TRUE_TAU."""
    from school_utils import TRUE_MU, TRUE_SIGMA, TRUE_TAU

    pooled, mbar, msd = [], [], []
    for seed in range(400):
        df, truth = simulate_scores(seed=seed)
        g = df.groupby("school")["score"]
        n, s = g.size(), g.std(ddof=1)
        pooled.append(np.sqrt(((n - 1) * s**2).sum() / (n.sum() - len(n))))
        tm = np.array(list(truth["school_means"].values()))
        mbar.append(tm.mean())
        msd.append(np.sqrt(np.mean((tm - TRUE_MU) ** 2)))
    # Monte-Carlo SEs: ~0.52/sqrt(400)=0.026 ; 1.29/sqrt(400)=0.065 ; ~0.9/sqrt(400)=0.05
    assert abs(np.mean(pooled) - TRUE_SIGMA) < 0.12
    assert abs(np.mean(mbar) - TRUE_MU) < 0.3
    assert abs(np.sqrt(np.mean(np.square(msd))) - TRUE_TAU) < 0.25
