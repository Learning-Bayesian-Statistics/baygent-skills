"""Pure-logic helpers for the churn analysis (unit-tested in tests/test_churn_lib.py).

Nothing in here touches PyMC: it is the data simulator, the train-statistics
standardizer, the held-out scoring rules and the mapping of the simulator's true
coefficients onto the model's standardized scale.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import rankdata

FEATURES = ["age", "tenure_months", "monthly_spend", "support_tickets_last_90d"]

# ---------------------------------------------------------------------------
# Ground truth of the SYNTHETIC data-generating process.
# eta = intercept + sum_j coef_j * (f_j(x_j) - center_j) / scale_j
# (f = log for tenure, identity otherwise). The analysis scripts never read this:
# only generate_data.py (to simulate) and 06_recovery.py (to check recovery).
# ---------------------------------------------------------------------------
TRUTH = {
    "intercept": -1.25,  # churn prob ~22% for a 42-year-old, 12-month, $60, 0-ticket customer
    "terms": {
        "age": {"transform": "identity", "center": 42.0, "scale": 13.0, "coef": -0.25},
        "tenure_months": {"transform": "log", "center": float(np.log(12.0)), "scale": 1.0, "coef": -0.55},
        "monthly_spend": {"transform": "identity", "center": 60.0, "scale": 25.0, "coef": 0.30},
        "support_tickets_last_90d": {"transform": "identity", "center": 0.0, "scale": 1.0, "coef": 0.30},
    },
}


def _apply(transform: str, x: np.ndarray) -> np.ndarray:
    if transform == "log":
        return np.log(x)
    if transform == "identity":
        return np.asarray(x, dtype=float)
    raise ValueError(f"unknown transform {transform!r}")


def invlogit(x):
    return 1.0 / (1.0 + np.exp(-x))


# ------------------------------------------------------------------ simulator
def true_linear_predictor(df: pd.DataFrame, truth: dict = TRUTH) -> np.ndarray:
    eta = np.full(len(df), truth["intercept"], dtype=float)
    for name, t in truth["terms"].items():
        eta += t["coef"] * (_apply(t["transform"], df[name].to_numpy()) - t["center"]) / t["scale"]
    return eta


def simulate_churn(n: int = 5000, seed: int = 0, truth: dict = TRUTH) -> tuple[pd.DataFrame, np.ndarray]:
    """Simulate a realistic-looking churn table. Returns (df, true churn probability)."""
    rng = np.random.default_rng(seed)
    age = np.clip(np.round(rng.normal(43, 13, n)), 18, 80).astype(int)
    # Older customers stay a bit longer; geometric-like tenure, capped at 72 months
    tenure_scale = 20.0 * np.exp(0.15 * (age - 43) / 13)
    tenure = np.minimum(np.ceil(rng.exponential(tenure_scale)), 72).astype(int)
    tenure = np.maximum(tenure, 1)
    # Spend drifts up slightly with tenure (add-ons), right-skewed
    spend = np.round(rng.lognormal(np.log(55) + 0.08 * np.log(tenure / 12), 0.40, n), 2)
    # Tickets: over-dispersed counts, slightly more for heavier spenders
    mu = 0.8 * np.sqrt(spend / 55)
    r = 1.5
    tickets = rng.negative_binomial(r, r / (r + mu)).astype(int)
    df = pd.DataFrame(
        {
            "customer_id": [f"C{i:05d}" for i in range(n)],
            "age": age,
            "tenure_months": tenure,
            "monthly_spend": spend,
            "support_tickets_last_90d": tickets,
        }
    )
    p = invlogit(true_linear_predictor(df, truth))
    df["churned"] = rng.binomial(1, p).astype(int)
    return df, p


# --------------------------------------------------------------- standardizer
@dataclass
class Standardizer:
    """Optional log, then centre/scale with TRAINING statistics (ddof=0)."""

    features: list[str]
    log_features: list[str] = field(default_factory=list)
    mean: dict[str, float] = field(default_factory=dict)
    sd: dict[str, float] = field(default_factory=dict)

    def _raw(self, df: pd.DataFrame, name: str) -> np.ndarray:
        return _apply("log" if name in self.log_features else "identity", df[name].to_numpy())

    @classmethod
    def fit(cls, df: pd.DataFrame, features, log_features=()):
        st = cls(features=list(features), log_features=list(log_features))
        for f in st.features:
            v = st._raw(df, f)
            st.mean[f] = float(v.mean())
            st.sd[f] = float(v.std(ddof=0))
        return st

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        return np.column_stack([(self._raw(df, f) - self.mean[f]) / self.sd[f] for f in self.features])

    def to_dict(self) -> dict:
        return {"features": self.features, "log_features": self.log_features, "mean": self.mean, "sd": self.sd}

    @classmethod
    def from_dict(cls, d: dict):
        return cls(
            features=list(d["features"]),
            log_features=list(d["log_features"]),
            mean=dict(d["mean"]),
            sd=dict(d["sd"]),
        )


def truth_on_model_scale(truth: dict, st: Standardizer) -> tuple[float, np.ndarray]:
    """Map the simulator's coefficients onto the model's standardized parameterization.

    truth term: b * (f(x) - c) / s ; model term: beta * (f(x) - m) / sd
    => beta = b * sd / s ; the intercept absorbs b * (m - c) / s.
    Only valid if the model applies the same transform f as the truth.
    """
    intercept = truth["intercept"]
    beta = []
    for f in st.features:
        t = truth["terms"][f]
        model_tf = "log" if f in st.log_features else "identity"
        if model_tf != t["transform"]:
            raise ValueError(f"{f}: model transform {model_tf} != true transform {t['transform']}")
        beta.append(t["coef"] * st.sd[f] / t["scale"])
        intercept += t["coef"] * (st.mean[f] - t["center"]) / t["scale"]
    return float(intercept), np.array(beta)


# -------------------------------------------------------------------- metrics
def posterior_mean_prob(prob_draws: np.ndarray) -> np.ndarray:
    """Posterior predictive P(y=1) = average of the per-draw probabilities (never the median)."""
    return np.asarray(prob_draws).mean(axis=0)


def pointwise_log_score(prob_draws: np.ndarray, y: np.ndarray) -> np.ndarray:
    """log p(y_i | data) under the posterior predictive (draws axis 0)."""
    p = posterior_mean_prob(prob_draws)
    y = np.asarray(y)
    return np.where(y == 1, np.log(p), np.log1p(-p))


def pointwise_brier(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    return (np.asarray(p, dtype=float) - np.asarray(y, dtype=float)) ** 2


def auc(p: np.ndarray, y: np.ndarray) -> float:
    """ROC AUC via the Mann-Whitney statistic (ties count 1/2)."""
    p = np.asarray(p, dtype=float)
    y = np.asarray(y)
    ranks = rankdata(p)  # average ranks for ties
    n_pos = int((y == 1).sum())
    n_neg = len(y) - n_pos
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def paired_diff(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Mean of the pointwise differences a - b and its standard error."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    return float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))
