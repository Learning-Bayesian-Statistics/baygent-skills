"""Shared paths and seeds."""

from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RESULTS = HERE / "churn-logistic"  # slug-named results folder
RESULTS.mkdir(exist_ok=True)

RANDOM_SEED = sum(map(ord, "churn-logistic-v1"))  # fixed, documented seed
SPLIT_SEED = sum(map(ord, "churn-train-test-split"))
TEST_FRACTION = 0.2

FEATURES = ["age", "tenure_months", "monthly_spend", "support_tickets_last_90d"]
TARGET = "churned"


def rng_for(tag: str) -> np.random.Generator:
    """One documented generator per script step, derived from RANDOM_SEED."""
    return np.random.default_rng([RANDOM_SEED, sum(map(ord, tag))])
