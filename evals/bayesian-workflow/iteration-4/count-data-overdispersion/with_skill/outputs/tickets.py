"""Support-ticket count models: simulator, features, PyMC models and predictive helpers.

Everything here is pure logic, unit-tested in tests/test_tickets.py.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pymc as pm
from scipy import stats

DOW_LABELS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
MODEL_KINDS = ("poisson", "negbin", "negbin_ext")


# --------------------------------------------------------------------------- helpers
def dow_index(dates) -> np.ndarray:
    """Monday=0 ... Sunday=6, aligned with DOW_LABELS."""
    return pd.DatetimeIndex(pd.to_datetime(dates)).day_of_week.to_numpy()


def time_scaling(n_days: int) -> tuple[float, float]:
    """Mean and SD (ddof=0) of the day index 0..n_days-1, used to standardise time."""
    t = np.arange(n_days, dtype=float)
    return float(t.mean()), float(t.std())


# --------------------------------------------------------------------------- simulator
def simulate_tickets(
    n_days: int = 180,
    end_date: str = "2026-10-23",
    seed: int = 0,
) -> tuple[pd.DataFrame, dict]:
    """Simulate daily support tickets for a B2B SaaS company.

    Generative story (log scale, so effects multiply):
      log mu_t = intercept + dow_effect[dow_t] + beta_release * release_t
                 + beta_post_release * release_{t-1} + slope * (t - t_mean)
                 + incident_effect * incident_t
      tickets_t ~ NegativeBinomial(mu_t, alpha)

    `incident_t` marks two unrecorded outage days: no predictor the user has explains them.
    The returned frame holds only what the user would see: date, day_of_week, release, tickets.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range(end=end_date, periods=n_days, freq="D")
    dow = dow_index(dates)

    # Weekly pattern: Monday backlog, quiet weekends. Sums to zero (like ZeroSumNormal).
    dow_effect = dict(zip(DOW_LABELS, [0.30, 0.20, 0.15, 0.10, 0.00, -0.45, -0.30]))
    truth = {
        "intercept": float(np.log(9.0)),  # ~9 tickets on an average non-release day
        "dow_effect": dow_effect,
        "beta_release": float(np.log(3.5)),  # release days ~3.5x
        "beta_post_release": float(np.log(1.5)),  # day after a release ~1.5x
        "trend_per_180_days": float(np.log(1.25)),  # +25% over the window (customer growth)
        "incident_effect": float(np.log(3.5)),
        "nb_alpha": 8.0,  # var = mu + mu^2 / alpha
    }
    t_mean, t_sd = time_scaling(n_days)
    slope = truth["trend_per_180_days"] / n_days
    truth["beta_trend"] = float(slope * t_sd)  # per SD of time, the model's scale
    truth["overdispersion"] = float(1 / np.sqrt(truth["nb_alpha"]))

    # Releases: a sprint release every ~14 days on Tue/Wed/Thu, plus a few hotfixes.
    release = np.zeros(n_days, dtype=int)
    first_tuesday = int(np.flatnonzero(dow == 1)[0])
    for start in range(first_tuesday, n_days, 14):
        day = start + int(rng.integers(0, 3))  # Tue, Wed or Thu
        if day < n_days:
            release[day] = 1
    weekdays = np.flatnonzero(dow < 5)
    hotfix_pool = np.setdiff1d(weekdays, np.flatnonzero(release))
    release[rng.choice(hotfix_pool, size=3, replace=False)] = 1

    post_release = np.r_[0, release[:-1]]

    # Two incident (outage) weekdays, away from releases and their spillover days.
    incident_pool = np.setdiff1d(weekdays, np.flatnonzero(release | post_release))
    incident_days = rng.choice(incident_pool, size=2, replace=False)
    incident = np.zeros(n_days, dtype=int)
    incident[incident_days] = 1
    truth["incident_dates"] = [str(d.date()) for d in dates[np.sort(incident_days)]]

    log_mu = (
        truth["intercept"]
        + np.array([dow_effect[DOW_LABELS[d]] for d in dow])
        + truth["beta_release"] * release
        + truth["beta_post_release"] * post_release
        + slope * (np.arange(n_days) - t_mean)
        + truth["incident_effect"] * incident
    )
    mu = np.exp(log_mu)
    a = truth["nb_alpha"]
    tickets = rng.negative_binomial(a, a / (a + mu)).astype(np.int64)

    df = pd.DataFrame(
        {
            "date": dates,
            "day_of_week": [DOW_LABELS[d] for d in dow],
            "release": release,
            "tickets": tickets,
        }
    )
    return df, truth


# --------------------------------------------------------------------------- features
def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add dow_idx, post_release (release on the previous calendar day) and time_std."""
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    out = out.sort_values("date").reset_index(drop=True)
    if not (out["date"].diff().dropna() == pd.Timedelta(days=1)).all():
        raise ValueError("Expected one row per consecutive calendar day.")
    out["dow_idx"] = dow_index(out["date"])
    out["post_release"] = np.r_[0, out["release"].to_numpy()[:-1]].astype(int)
    t_mean, t_sd = time_scaling(len(out))
    out["time_std"] = (np.arange(len(out)) - t_mean) / t_sd
    return out


def scenario_grid(time_std: float) -> pd.DataFrame:
    """Every day of week, with and without a release; no spillover; time fixed at time_std."""
    rows = [(d, r) for r in (0, 1) for d in range(7)]
    grid = pd.DataFrame(rows, columns=["dow_idx", "release"])
    grid["day_of_week"] = [DOW_LABELS[d] for d in grid["dow_idx"]]
    grid["post_release"] = 0
    grid["time_std"] = float(time_std)
    return grid


# --------------------------------------------------------------------------- models
def build_model(df: pd.DataFrame, kind: str) -> pm.Model:
    """Count regression with a log link. `df` must come from add_features()."""
    if kind not in MODEL_KINDS:
        raise ValueError(f"kind must be one of {MODEL_KINDS}, got {kind!r}")
    coords = {"dow": DOW_LABELS, "day": df["date"].dt.strftime("%Y-%m-%d").to_numpy()}
    with pm.Model(coords=coords) as model:
        dow_idx = pm.Data("dow_idx", df["dow_idx"].to_numpy(), dims="day")
        release = pm.Data("release", df["release"].to_numpy().astype(float), dims="day")

        # Intercept: log tickets on an average-weekday, non-release day. The user says most
        # days have 5-15 tickets: Normal(log 9, 0.5) puts 94% of mass on ~3.5-23 tickets/day.
        intercept = pm.Normal("intercept", mu=np.log(9.0), sigma=0.5)
        # Day-of-week deviations, sum-to-zero so the intercept stays the weekly average.
        # sigma=0.5 allows a day to be ~2.7x busier/quieter than average at 2 SD.
        dow_effect = pm.ZeroSumNormal("dow_effect", sigma=0.5, dims="dow")
        # Release multiplier exp(beta): Normal(0, 1) is centred on "no effect" and puts 94%
        # of mass on a 0.15x-6.6x multiplier, wide enough for 40+ spikes from a ~10 baseline.
        beta_release = pm.Normal("beta_release", mu=0.0, sigma=1.0)

        eta = intercept + dow_effect[dow_idx] + beta_release * release

        if kind == "negbin_ext":
            post = pm.Data(
                "post_release", df["post_release"].to_numpy().astype(float), dims="day"
            )
            time_std = pm.Data("time_std", df["time_std"].to_numpy(), dims="day")
            # Day-after-release spillover: smaller than the release itself, so a tighter
            # Normal(0, 0.5) (94% within 0.4x-2.6x).
            beta_post = pm.Normal("beta_post_release", mu=0.0, sigma=0.5)
            # Trend per SD of time (~52 days). Normal(0, 0.3): 94% within +/-0.56 per SD,
            # i.e. at most ~2.6x growth or decline over 6 months, generous for a SaaS base.
            beta_trend = pm.Normal("beta_trend", mu=0.0, sigma=0.3)
            eta = eta + beta_post * post + beta_trend * time_std

        mu = pm.Deterministic("mu", pm.math.exp(eta), dims="day")

        y = df["tickets"].to_numpy()
        if kind == "poisson":
            pm.Poisson("tickets", mu=mu, observed=y, shape=dow_idx.shape, dims="day")
        else:
            # Overdispersion phi^{-1/2}, with var = mu + mu^2 * overdispersion^2. 0 means
            # Poisson (the nested base model), so an Exponential(1) prior that keeps mass near
            # 0 is deliberate (PC-prior style shrinkage toward Poisson); its tail still allows
            # heavy overdispersion. Named `overdispersion`, never `alpha` (psense plot crash).
            overdispersion = pm.Exponential("overdispersion", lam=1.0)
            nb_alpha = pm.Deterministic("nb_alpha", 1.0 / overdispersion**2)
            pm.NegativeBinomial(
                "tickets", mu=mu, alpha=nb_alpha, observed=y, shape=dow_idx.shape, dims="day"
            )
    return model


def set_scenario_data(model: pm.Model, grid: pd.DataFrame, day_labels=None) -> None:
    """Swap every pm.Data container for the scenario design (call inside `with model`).

    `day_labels` (optional) become the `day` coordinate, so ArviZ plots carry readable labels.
    """
    data = {
        "dow_idx": grid["dow_idx"].to_numpy(),
        "release": grid["release"].to_numpy().astype(float),
    }
    if "post_release" in model.named_vars:
        data["post_release"] = grid["post_release"].to_numpy().astype(float)
        data["time_std"] = grid["time_std"].to_numpy().astype(float)
    missing = {
        name for name in model.named_vars
        if name in {"dow_idx", "release", "post_release", "time_std"}
    } - set(data)
    if missing:  # guard against silently mixing designs
        raise RuntimeError(f"Scenario is missing data containers: {missing}")
    day = np.arange(len(grid)) if day_labels is None else np.asarray(day_labels)
    if len(day) != len(grid):
        raise ValueError("day_labels must have one entry per scenario row.")
    pm.set_data(data, model=model, coords={"day": day})


# --------------------------------------------------------------------------- predictive
def nb_prob_at_least(mu, alpha, k: int) -> float:
    """Posterior predictive P(Y >= k), averaging per-draw NB tail probabilities.

    The predictive probability is the MEAN over posterior draws (never the median).
    PyMC's NB(mu, alpha) is scipy's nbinom(n=alpha, p=alpha / (alpha + mu)).
    """
    mu = np.asarray(mu, dtype=float)
    alpha = np.asarray(alpha, dtype=float)
    per_draw = stats.nbinom.sf(k - 1, n=alpha, p=alpha / (alpha + mu))
    return float(np.mean(per_draw))
