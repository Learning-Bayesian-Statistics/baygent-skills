"""Hierarchical NegBinomial model of factory injury counts with a program effect.

Generative story: each factory has its own baseline injury rate per employee-month
(partially pooled). All factories share a month-of-year seasonal pattern and a slow
secular trend. When the safety program starts, each factory's rate is multiplied by
its own rate ratio, drawn around a population (typical-factory) rate ratio. Monthly
counts are NegBinomial around (rate x employees) to allow extra-Poisson noise.

The prior on the population log rate ratio (``log_rr``) is the object of the
sensitivity analysis and is passed in as ``effect_prior``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pymc as pm

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# Named priors for the program effect, on the log rate-ratio scale.
EFFECT_PRIORS = {
    # User's prior: previous study says RR ~ 0.75. No SE was given, so sd=0.10 is our
    # translation: 89% prior ETI for RR ~ [0.64, 0.88]. Replace sd with the previous
    # study's standard error of log RR if available.
    "informative": {"family": "normal", "mu": float(np.log(0.75)), "sigma": 0.10},
    # Same centre, doubled sd: discounts the previous study for transportability
    # (different factories, era, implementation fidelity).
    "informative_discounted": {"family": "normal", "mu": float(np.log(0.75)), "sigma": 0.20},
    # Heavy-tailed version of the user's prior: same centre/scale, but if the data
    # disagree the prior's tails let go instead of dragging the estimate.
    "informative_studentt": {"family": "studentt", "nu": 3, "mu": float(np.log(0.75)), "sigma": 0.10},
    # Neutral / weakly informative: RR 89% prior ETI ~ [0.44, 2.27]; rules out
    # absurd effects (e.g. 10x) but takes no side.
    "weakly_informative": {"family": "normal", "mu": 0.0, "sigma": 0.50},
    # Skeptical (Spiegelhalter-style): centred on no effect, as confident as the
    # user's prior. Asks: would a doubter be convinced by these data?
    "skeptical": {"family": "normal", "mu": 0.0, "sigma": 0.10},
}


def _effect_prior(spec: dict):
    if spec["family"] == "normal":
        return pm.Normal("log_rr", mu=spec["mu"], sigma=spec["sigma"])
    if spec["family"] == "studentt":
        return pm.StudentT("log_rr", nu=spec["nu"], mu=spec["mu"], sigma=spec["sigma"])
    raise ValueError(f"unknown family {spec['family']}")


def build_model(
    df: pd.DataFrame,
    effect_prior: dict,
    include_trend: bool = True,
    nb_alpha_prior: tuple = (2.0, 0.1),
    trend_sigma: float = 0.1,
) -> pm.Model:
    factory_idx, factories = pd.factorize(df["factory"], sort=True)
    n_months = df["month_index"].nunique()
    t_years = (df["month_index"].to_numpy() - (n_months - 1) / 2) / 12  # 0 = program start
    coords = {"factory": list(factories), "month_of_year": MONTHS, "obs": df.index.to_numpy()}

    with pm.Model(coords=coords) as model:
        fac = pm.Data("factory_idx", factory_idx, dims="obs")
        moy = pm.Data("moy_idx", df["month_of_year"].to_numpy() - 1, dims="obs")
        post = pm.Data("post", df["post"].to_numpy(), dims="obs")
        t = pm.Data("t_years", t_years, dims="obs")
        log_emp = pm.Data("log_employees", np.log(df["employees"].to_numpy()), dims="obs")

        # --- Priors ---
        # Baseline log injuries per employee-month. US manufacturing runs ~3-4
        # recordable injuries per 100 FTE-years (~0.003 / employee-month); sd=1 on the
        # log scale spans ~0.4 to ~25 per 100 FTE-years (95%) -- weakly informative.
        intercept = pm.Normal("intercept", mu=np.log(0.003), sigma=1.0)
        # Between-factory SD of log baseline rates: factories plausibly differ by ~x1.5-x3.
        # Gamma(2, 4): mean 0.5, keeps mass off 0 (no funnel) and below ~1.4.
        sigma_factory = pm.Gamma("sigma_factory", alpha=2, beta=4)
        z_factory = pm.Normal("z_factory", 0, 1, dims="factory")  # non-centred
        # Month-of-year effects, sum-to-zero: seasonal swings of ~+-20% are plausible.
        season = pm.ZeroSumNormal("season", sigma=0.2, dims="month_of_year")
        # Secular trend in log rate per year (no control group, so this is what
        # separates the program from background decline). Normal(0, 0.1): up to ~+-20%/yr.
        trend = pm.Normal("trend", 0, trend_sigma) if include_trend else 0.0

        # Program effect: population (typical-factory) log rate ratio -- the prior
        # under scrutiny.
        log_rr = _effect_prior(effect_prior)
        pm.Deterministic("rate_ratio", pm.math.exp(log_rr))
        # Factory-to-factory variation in program effectiveness. Gamma(2, 10): mean 0.2,
        # i.e. factory RRs typically within ~+-20% of the typical factory; avoids 0.
        sigma_effect = pm.Gamma("sigma_effect", alpha=2, beta=10)
        z_effect = pm.Normal("z_effect", 0, 1, dims="factory")  # non-centred
        factory_log_rr = pm.Deterministic(
            "factory_log_rr", log_rr + sigma_effect * z_effect, dims="factory"
        )

        # NegBinomial dispersion: var = mu + mu^2/alpha. Gamma(2, 0.1): mean 20,
        # 95% ~[2.4, 56] -- from strong overdispersion to nearly Poisson.
        nb_alpha = pm.Gamma("nb_alpha", alpha=nb_alpha_prior[0], beta=nb_alpha_prior[1])

        # --- Data model ---
        log_mu = (
            log_emp
            + intercept
            + sigma_factory * z_factory[fac]
            + season[moy]
            + trend * t
            + post * factory_log_rr[fac]
        )
        pm.NegativeBinomial(
            "injuries",
            mu=pm.math.exp(log_mu),
            alpha=nb_alpha,
            observed=df["injuries"].to_numpy(),
            dims="obs",
        )
    return model
