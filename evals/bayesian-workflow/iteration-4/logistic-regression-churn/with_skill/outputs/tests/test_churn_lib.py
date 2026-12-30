"""Tests for the pure-logic helpers in churn_lib.py (written before the implementation).

Run with:
    <env>/bin/python -m pytest tests/ -q
"""

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import churn_lib as cl  # noqa: E402

FEATURES = ["age", "tenure_months", "monthly_spend", "support_tickets_last_90d"]


# ---------------------------------------------------------------- standardizer
def test_standardizer_uses_train_statistics_on_test():
    train = pd.DataFrame({"a": [0.0, 2.0, 4.0], "b": [10.0, 10.0, 40.0]})
    test = pd.DataFrame({"a": [100.0, 102.0], "b": [10.0, 40.0]})
    st = cl.Standardizer.fit(train, ["a", "b"])
    z_test = st.transform(test)
    # train mean of a = 2, sd (ddof=0) = sqrt(8/3)
    np.testing.assert_allclose(z_test[:, 0], (test["a"] - 2.0) / np.sqrt(8 / 3))
    # Test data must NOT be re-centred on its own mean
    assert abs(z_test[:, 0].mean()) > 10


def test_standardizer_train_transform_is_standard():
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"a": rng.normal(5, 3, 500), "b": rng.exponential(2, 500)})
    st = cl.Standardizer.fit(df, ["a", "b"])
    z = st.transform(df)
    np.testing.assert_allclose(z.mean(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(z.std(axis=0), 1, atol=1e-12)


def test_standardizer_log_transform_applied_before_scaling():
    df = pd.DataFrame({"t": [1.0, np.e, np.e**2]})
    st = cl.Standardizer.fit(df, ["t"], log_features=["t"])
    z = st.transform(df)[:, 0]
    # log values 0,1,2 -> mean 1, sd sqrt(2/3)
    np.testing.assert_allclose(z, (np.array([0, 1, 2]) - 1) / np.sqrt(2 / 3))


def test_standardizer_roundtrip_dict():
    df = pd.DataFrame({"a": [1.0, 2.0, 5.0], "b": [1.0, 4.0, 9.0]})
    st = cl.Standardizer.fit(df, ["a", "b"], log_features=["b"])
    st2 = cl.Standardizer.from_dict(st.to_dict())
    np.testing.assert_allclose(st.transform(df), st2.transform(df))


# -------------------------------------------------------------------- metrics
def test_mean_prob_uses_mean_not_median():
    # draws x obs; for obs 0 mean=0.4, median=0.1
    draws = np.array([[0.1], [0.1], [1.0]])
    np.testing.assert_allclose(cl.posterior_mean_prob(draws), [0.4])


def test_log_score_matches_hand_computation():
    draws = np.array([[0.2, 0.9], [0.4, 0.7]])  # (S=2, N=2)
    y = np.array([0, 1])
    p = draws.mean(axis=0)  # [0.3, 0.8]
    expected = np.array([np.log(0.7), np.log(0.8)])
    np.testing.assert_allclose(cl.pointwise_log_score(draws, y), expected)


def test_brier():
    p = np.array([0.0, 1.0, 0.5])
    y = np.array([0, 0, 1])
    np.testing.assert_allclose(cl.pointwise_brier(p, y), [0.0, 1.0, 0.25])


def _auc_bruteforce(p, y):
    pos = p[y == 1]
    neg = p[y == 0]
    tot = 0.0
    for a, b in itertools.product(pos, neg):
        tot += 1.0 if a > b else (0.5 if a == b else 0.0)
    return tot / (len(pos) * len(neg))


def test_auc_matches_bruteforce_with_ties():
    rng = np.random.default_rng(3)
    p = rng.integers(0, 6, 60) / 5.0  # many ties
    y = rng.integers(0, 2, 60)
    assert cl.auc(p, y) == pytest.approx(_auc_bruteforce(p, y))


def test_auc_direction():
    p = np.array([0.1, 0.2, 0.8, 0.9])
    y = np.array([0, 0, 1, 1])
    assert cl.auc(p, y) == 1.0
    assert cl.auc(1 - p, y) == 0.0


def test_paired_difference_se():
    a = np.array([1.0, 2.0, 3.0, 4.0])
    b = np.array([0.0, 2.0, 2.0, 5.0])
    d = a - b
    mean, se = cl.paired_diff(a, b)
    assert mean == pytest.approx(d.mean())
    assert se == pytest.approx(d.std(ddof=1) / np.sqrt(len(d)))


# ------------------------------------------------- truth -> model-scale mapping
def test_truth_to_model_scale_reproduces_linear_predictor():
    rng = np.random.default_rng(7)
    df = cl.simulate_churn(n=800, seed=11)[0]
    truth = cl.TRUTH
    st = cl.Standardizer.fit(df, FEATURES, log_features=["tenure_months"])
    intercept_m, beta_m = cl.truth_on_model_scale(truth, st)
    eta_truth = cl.true_linear_predictor(df, truth)
    eta_model = intercept_m + st.transform(df) @ beta_m
    np.testing.assert_allclose(eta_model, eta_truth, atol=1e-10)
    # Also on held-out rows standardized with the *train* stats
    df2 = cl.simulate_churn(n=200, seed=99)[0]
    np.testing.assert_allclose(
        intercept_m + st.transform(df2) @ beta_m,
        cl.true_linear_predictor(df2, truth),
        atol=1e-10,
    )
    del rng


# --------------------------------------------------------------- generator
def test_simulator_shapes_ranges_and_determinism():
    df, p = cl.simulate_churn(n=5000, seed=123)
    df2, _ = cl.simulate_churn(n=5000, seed=123)
    pd.testing.assert_frame_equal(df, df2)
    assert list(df.columns) == ["customer_id", *FEATURES, "churned"]
    assert len(df) == 5000
    assert df["age"].between(18, 80).all()
    assert df["tenure_months"].between(1, 72).all()
    assert (df["tenure_months"] == df["tenure_months"].round()).all()
    assert (df["monthly_spend"] > 0).all()
    assert (df["support_tickets_last_90d"] >= 0).all()
    assert set(df["churned"].unique()) <= {0, 1}
    assert 0.12 < df["churned"].mean() < 0.35
    assert p.shape == (5000,)
    assert ((p > 0) & (p < 1)).all()
