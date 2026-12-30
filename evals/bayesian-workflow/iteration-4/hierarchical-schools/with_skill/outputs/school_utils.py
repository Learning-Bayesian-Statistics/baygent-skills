"""Pure-logic helpers for the school-scores analysis (unit-tested in test_school_utils.py).

Kept free of PyMC so they can be tested quickly and reused for cross-checks.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Synthetic design: 15 schools, 200 students, deliberately unbalanced.
# Three schools have only 5 students; the largest has 30. Sizes are listed in a
# shuffled order so school label is not confounded with school size.
# ---------------------------------------------------------------------------
SCHOOL_SIZES = (12, 5, 22, 8, 30, 5, 15, 10, 25, 6, 17, 5, 20, 7, 13)

# True data-generating values. Outcome = IRT-type scale score (no hard floor or
# ceiling; designed so a typical student scores ~60 and nearly all fall in 20-110).
TRUE_MU = 62.0      # district-wide average school mean
TRUE_TAU = 5.0      # between-school SD of school means
TRUE_SIGMA = 10.0   # within-school (student-level) SD


def _num(x):
    """Keep xarray objects (named-dim broadcasting); coerce everything else to float arrays."""
    return x if hasattr(x, "dims") else np.asarray(x, dtype=float)


def _out(x):
    """Plain float for 0-d numpy results; arrays / DataArrays unchanged."""
    return float(x) if (not hasattr(x, "dims") and np.ndim(x) == 0) else x


def icc(tau, sigma):
    """Intraclass correlation: share of total variance that is between schools."""
    tau, sigma = _num(tau), _num(sigma)
    return _out(tau**2 / (tau**2 + sigma**2))


def simulate_scores(seed: int, sizes=SCHOOL_SIZES, mu=TRUE_MU, tau=TRUE_TAU, sigma=TRUE_SIGMA):
    """Simulate student test scores from a varying-intercept Normal model.

    Returns (df, truth) where df has columns school, student_id, score and truth holds
    the generating parameters plus the realised school means.
    """
    rng = np.random.default_rng(seed)
    n_schools = len(sizes)
    labels = [f"S{j + 1:02d}" for j in range(n_schools)]
    school_means = rng.normal(mu, tau, size=n_schools)
    rows = []
    for label, n_j, theta_j in zip(labels, sizes, school_means):
        scores = rng.normal(theta_j, sigma, size=n_j)
        for k, s in enumerate(scores):
            rows.append({"school": label, "student_id": f"{label}-{k + 1:02d}", "score": round(float(s), 1)})
    df = pd.DataFrame(rows)
    truth = {
        "mu": float(mu),
        "tau": float(tau),
        "sigma": float(sigma),
        "icc": icc(tau, sigma),
        "school_means": {lab: float(m) for lab, m in zip(labels, school_means)},
        "seed": int(seed),
    }
    return df, truth


def encode_schools(labels):
    """Map school labels to integer indices. coords are sorted; coords[idx] == labels."""
    labels = pd.Series(labels)
    coords = np.array(sorted(labels.unique()))
    lookup = {lab: i for i, lab in enumerate(coords)}
    idx = labels.map(lookup).to_numpy().astype(np.int64)
    return idx, coords


def shrinkage_factor(n, tau, sigma):
    """Weight on the grand mean in the conditional posterior of a school mean.

    B_j = (sigma^2 / n_j) / (sigma^2 / n_j + tau^2); B -> 1 is complete pooling.
    """
    n, tau, sigma = _num(n), _num(tau), _num(sigma)
    se2 = sigma**2 / n
    return _out(se2 / (se2 + tau**2))


def conditional_school_mean(ybar, n, mu, tau, sigma):
    """E[theta_j | y, mu, tau, sigma] for the Normal-Normal model (precision weighting)."""
    B = shrinkage_factor(n, tau, sigma)
    return _out(B * _num(mu) + (1 - B) * _num(ybar))


def school_summaries(df, group="school", value="score"):
    """Per-school n, mean and SD (sample SD, ddof=1), indexed by sorted school label."""
    g = df.groupby(group)[value]
    out = pd.DataFrame({"n": g.size(), "mean": g.mean(), "sd": g.std(ddof=1)})
    return out.sort_index()
