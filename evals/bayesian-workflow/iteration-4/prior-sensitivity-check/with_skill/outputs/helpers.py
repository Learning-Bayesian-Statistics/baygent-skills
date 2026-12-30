"""Pure-logic helpers for the safety-program analysis (tested in test_helpers.py).

- simulate_injuries: synthetic factory x month injury panel with a known truth
- normal_update / likelihood_from_posterior: conjugate-normal algebra used for the
  fast prior-sensitivity map (validated against full MCMC refits)
- decision_summary: posterior summaries on the rate-ratio scale
- prior_data_conflict: Box-style check of prior vs data-only estimate
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

# ------------------------------------------------------------------ simulator


def simulate_injuries(
    rng: np.random.Generator,
    n_factories: int = 30,
    n_pre: int = 24,
    n_post: int = 24,
    employees_scale: float = 350.0,
    baseline_rate: float = 0.0028,  # injuries per employee-month (~3.4 per 100 FTE-years)
    sigma_factory: float = 0.35,  # SD of factory log baseline rates
    season_amplitude: float = 0.10,  # +-10% sinusoidal seasonality, summer peak
    trend_per_year: float = -0.03,  # secular decline in log rate per year
    true_rate_ratio: float = 0.85,  # typical-factory program effect (population median)
    sigma_effect: float = 0.10,  # SD of factory-level log rate ratios
    nb_alpha: float = 10.0,  # NegBinomial dispersion (var = mu + mu^2 / alpha)
):
    """Simulate monthly injury counts; the program starts in month ``n_pre`` everywhere.

    Returns ``(df, truth)``. ``df`` has one row per factory-month.
    """
    n_months = n_pre + n_post
    factories = np.arange(n_factories)

    base_employees = np.maximum(40, employees_scale * np.exp(rng.normal(0, 0.6, n_factories)))
    factory_log_rate = np.log(baseline_rate) + sigma_factory * rng.normal(size=n_factories)
    true_log_rr = np.log(true_rate_ratio)
    factory_log_rr = true_log_rr + sigma_effect * rng.normal(size=n_factories)

    fac = np.repeat(factories, n_months)
    month_index = np.tile(np.arange(n_months), n_factories)
    month_of_year = month_index % 12 + 1
    post = (month_index >= n_pre).astype(int)
    t_years = (month_index - (n_months - 1) / 2) / 12

    employees = np.round(
        base_employees[fac] * np.exp(rng.normal(0, 0.03, fac.size))
    ).astype(int)
    log_mu = (
        np.log(employees)
        + factory_log_rate[fac]
        + season_amplitude * np.sin(2 * np.pi * (month_of_year - 4) / 12)
        + trend_per_year * t_years
        + post * factory_log_rr[fac]
    )
    mu = np.exp(log_mu)
    lam = mu * rng.gamma(shape=nb_alpha, scale=1 / nb_alpha, size=mu.size)
    injuries = rng.poisson(lam).astype(np.int64)

    df = pd.DataFrame(
        {
            "factory": [f"F{f + 1:02d}" for f in fac],
            "month_index": month_index,
            "month_of_year": month_of_year,
            "year_month": pd.period_range("2022-01", periods=n_months, freq="M")
            .astype(str)
            .to_numpy()[month_index],
            "post": post,
            "employees": employees,
            "injuries": injuries,
        }
    )
    truth = {
        "true_rate_ratio": float(true_rate_ratio),
        "true_log_rr": float(true_log_rr),
        "realized_mean_log_rr_30_factories": float(factory_log_rr.mean()),
        "sigma_effect": float(sigma_effect),
        "sigma_factory": float(sigma_factory),
        "baseline_rate_per_employee_month": float(baseline_rate),
        "season_amplitude": float(season_amplitude),
        "trend_per_year": float(trend_per_year),
        "nb_alpha": float(nb_alpha),
        "program_start_month": int(n_pre),
        "n_factories": int(n_factories),
        "n_months": int(n_months),
    }
    return df, truth


# ------------------------------------------------------- conjugate-normal algebra


def normal_update(prior_mu, prior_sd, like_mu, like_sd):
    """Posterior of a Normal mean given a Normal prior and a Normal likelihood summary."""
    prior_prec = 1.0 / np.square(prior_sd)
    like_prec = 1.0 / np.square(like_sd)
    post_prec = prior_prec + like_prec
    post_mu = (prior_prec * prior_mu + like_prec * like_mu) / post_prec
    return post_mu, 1.0 / np.sqrt(post_prec)


def likelihood_from_posterior(post_mu, post_sd, prior_mu, prior_sd):
    """Divide a Normal prior out of a (near-)Normal posterior to get the likelihood summary."""
    like_prec = 1.0 / post_sd**2 - 1.0 / prior_sd**2
    if like_prec <= 0:
        raise ValueError("Posterior is wider than the prior; cannot recover a likelihood.")
    like_mu = (post_mu / post_sd**2 - prior_mu / prior_sd**2) / like_prec
    return like_mu, 1.0 / np.sqrt(like_prec)


# ------------------------------------------------------------- summaries


def decision_summary(log_rr_draws) -> dict:
    """Decision-relevant summaries of the program rate ratio from log-RR draws."""
    log_rr = np.asarray(log_rr_draws, dtype=float).ravel()
    rr = np.exp(log_rr)
    lo, hi = np.quantile(rr, [0.055, 0.945])
    return {
        "rr_mean": float(rr.mean()),
        "rr_median": float(np.median(rr)),
        "rr_sd": float(rr.std()),
        "rr_eti89": [float(lo), float(hi)],
        "log_rr_mean": float(log_rr.mean()),
        "log_rr_sd": float(log_rr.std()),
        "p_rr_lt_1": float((rr < 1.0).mean()),
        "p_rr_lt_0.9": float((rr < 0.9).mean()),
        "p_rr_lt_0.8": float((rr < 0.8).mean()),
    }


def prior_data_conflict(prior_mu, prior_sd, like_mu, like_sd):
    """z-score and two-sided tail probability of the data-only estimate under the prior.

    Under the prior, the data-only estimate is predicted to be
    Normal(prior_mu, prior_sd^2 + like_sd^2).
    """
    z = (like_mu - prior_mu) / np.sqrt(prior_sd**2 + like_sd**2)
    return float(z), float(2 * stats.norm.sf(abs(z)))


def grid_posterior(prior_logpdf, like_mu, like_sd, lo=-2.0, hi=1.5, n=20001) -> dict:
    """Posterior of log RR on a fine grid: any prior x Normal likelihood summary."""
    x = np.linspace(lo, hi, n)
    logp = prior_logpdf(x) + stats.norm.logpdf(x, like_mu, like_sd)
    w = np.exp(logp - logp.max())
    w /= w.sum()
    mean = float((w * x).sum())
    cdf = np.cumsum(w)
    return {
        "log_rr_mean": mean,
        "log_rr_sd": float(np.sqrt((w * (x - mean) ** 2).sum())),
        "rr_mean": float((w * np.exp(x)).sum()),
        "rr_median": float(np.exp(np.interp(0.5, cdf, x))),
        "rr_eti89": [float(np.exp(np.interp(q, cdf, x))) for q in (0.055, 0.945)],
        "p_rr_lt_1": float(w[x < 0].sum()),
        "p_rr_lt_0.9": float(w[x < np.log(0.9)].sum()),
        "p_rr_lt_0.8": float(w[x < np.log(0.8)].sum()),
    }
