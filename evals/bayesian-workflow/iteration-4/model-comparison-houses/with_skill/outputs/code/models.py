"""The two competing house-price models, defined once so fits and CV refits match exactly.

Both models regress log(price) on standardized square footage and bedrooms and share
*identical* priors on every shared parameter, so any ELPD difference comes from the
neighborhood structure, not from different priors on the common part.

Outcome scale: log(price). Prices are positive and right-skewed, and neighborhood /
size effects are multiplicative (percent), so a Normal on log-price is the natural
data model. NOTE: ELPDs are only comparable between models fitted to the *same*
outcome scale; comparing a log-price model with a raw-price model needs a Jacobian
correction (``azs.loo(..., log_jacobian=...)``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pymc as pm

LOG_PRICE_CENTER = float(np.log(400_000))  # domain anchor, NOT the sample mean


class Standardizer:
    """Fixed predictor standardization (computed once on the full design, X only)."""

    def __init__(self, df: pd.DataFrame):
        self.mean = {c: float(df[c].mean()) for c in ("sqft", "bedrooms")}
        self.sd = {c: float(df[c].std()) for c in ("sqft", "bedrooms")}

    def __call__(self, df: pd.DataFrame, col: str) -> np.ndarray:
        return ((df[col] - self.mean[col]) / self.sd[col]).to_numpy()


def _shared_priors():
    # --- Priors shared by BOTH models (identical on purpose: fair comparison) ---
    # Log-price of an average-size house in an average neighborhood. Centered on a
    # domain anchor of $400k; sd 0.5 puts ±2 SD at ~$150k-$1.1M — wide for one metro
    # area but excludes absurd values ($1k or $100M homes).
    intercept = pm.Normal("intercept", mu=LOG_PRICE_CENTER, sigma=0.5)
    # Per 1 SD of sqft (~600 sq ft): ±2 prior SD = ±50% price, comfortably covering
    # realistic size premia (10–30% per extra 600 sq ft) without allowing 5x jumps.
    beta_sqft = pm.Normal("beta_sqft", mu=0.0, sigma=0.25)
    # Per 1 SD of bedrooms (~1 bedroom) holding sqft fixed: same weakly informative
    # scale; sign left open (more, smaller rooms can lower value at fixed sqft).
    beta_bed = pm.Normal("beta_bed", mu=0.0, sigma=0.25)
    # Residual SD on log-price: Gamma(2, 8) has mean 0.25 (±25% scatter), keeps away
    # from 0 and from implausible >80% scatter (P(sigma>0.6) < 2%).
    sigma = pm.Gamma("sigma", alpha=2.0, beta=8.0)
    return intercept, beta_sqft, beta_bed, sigma


def build_pooled(df: pd.DataFrame, std: Standardizer, neighborhoods=None) -> pm.Model:
    """Model A: complete pooling — log(price) ~ sqft + bedrooms."""
    coords = {"obs": np.arange(len(df))}
    with pm.Model(coords=coords) as model:
        x_sqft = pm.Data("x_sqft", std(df, "sqft"), dims="obs")
        x_bed = pm.Data("x_bed", std(df, "bedrooms"), dims="obs")
        intercept, beta_sqft, beta_bed, sigma = _shared_priors()
        mu = intercept + beta_sqft * x_sqft + beta_bed * x_bed
        pm.Normal(
            "log_price", mu=mu, sigma=sigma,
            observed=np.log(df["price"].to_numpy()), shape=x_sqft.shape, dims="obs",
        )
    return model


def build_hierarchical(df: pd.DataFrame, std: Standardizer, neighborhoods) -> pm.Model:
    """Model B: varying intercepts by neighborhood (partial pooling), non-centered.

    ``neighborhoods`` is the FULL list of neighborhood labels, so a CV refit that
    holds out whole neighborhoods keeps the same coordinates (held-out neighborhoods
    simply get no data, so their effects stay at the prior).
    """
    neighborhoods = list(neighborhoods)
    nbhd_idx = pd.Categorical(df["neighborhood"], categories=neighborhoods).codes
    if (nbhd_idx < 0).any():
        raise ValueError("unknown neighborhood label in df")
    coords = {"obs": np.arange(len(df)), "neighborhood": neighborhoods}
    with pm.Model(coords=coords) as model:
        x_sqft = pm.Data("x_sqft", std(df, "sqft"), dims="obs")
        x_bed = pm.Data("x_bed", std(df, "bedrooms"), dims="obs")
        nbhd = pm.Data("nbhd_idx", nbhd_idx, dims="obs")
        intercept, beta_sqft, beta_bed, sigma = _shared_priors()
        # Between-neighborhood SD of the location premium on log-price. Gamma(2, 8):
        # mean 0.25 (±25% for the same house across neighborhoods), avoids the
        # near-zero funnel region (skill guardrail: no HalfCauchy/HalfFlat), and
        # P(sigma_nbhd > 0.6) < 2% — location premia beyond ±80% are implausible
        # inside one market.
        sigma_nbhd = pm.Gamma("sigma_nbhd", alpha=2.0, beta=8.0)
        # Non-centered: many neighborhoods have 1–5 sales (skill rule of thumb).
        nbhd_z = pm.Normal("nbhd_z", 0.0, 1.0, dims="neighborhood")
        nbhd_effect = pm.Deterministic("nbhd_effect", nbhd_z * sigma_nbhd, dims="neighborhood")
        mu = intercept + beta_sqft * x_sqft + beta_bed * x_bed + nbhd_effect[nbhd]
        pm.Normal(
            "log_price", mu=mu, sigma=sigma,
            observed=np.log(df["price"].to_numpy()), shape=x_sqft.shape, dims="obs",
        )
    return model


BUILDERS = {"pooled": build_pooled, "hierarchical": build_hierarchical}
PARAMS = {
    "pooled": ["intercept", "beta_sqft", "beta_bed", "sigma"],
    "hierarchical": ["intercept", "beta_sqft", "beta_bed", "sigma", "sigma_nbhd"],
}
