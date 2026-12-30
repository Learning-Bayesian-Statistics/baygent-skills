"""Shared logic for the blood-pressure drug analysis.

Contents
--------
- simulate_trial      : synthetic randomized trial (the user supplied no data)
- normal_from_range   : turn "the effect is probably between a and b" into a Normal prior
- gamma_from_range    : same, for a positive scale parameter (Gamma, mode away from 0)
- build_ancova        : the PyMC model (Bayesian ANCOVA), with swappable priors
- prob_below / eti / natural_frequency : posterior summaries for the report
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import preliz as pz
import pymc as pm

# --------------------------------------------------------------------------------------
# 0. Data location: synthetic by default; point BP_TRIAL_CSV at the real trial file
#    (columns: patient_id, group, treated, sbp_pre, sbp_post) to run on real data.
# --------------------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
SYNTHETIC_CSV = os.path.join(HERE, "data", "bp_trial_synthetic.csv")
REQUIRED_COLUMNS = ["patient_id", "group", "treated", "sbp_pre", "sbp_post"]


def is_synthetic() -> bool:
    return "BP_TRIAL_CSV" not in os.environ


def data_path() -> str:
    return os.environ.get("BP_TRIAL_CSV", SYNTHETIC_CSV)


def load_trial(path: str | None = None) -> pd.DataFrame:
    """Load the trial CSV and fail loudly on anything the model can't handle."""
    df = pd.read_csv(path or data_path())
    missing_cols = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing_cols:
        raise ValueError(f"missing columns: {sorted(missing_cols)}")
    if df[REQUIRED_COLUMNS].isna().any().any():
        raise ValueError(
            "missing values found: decide how to handle dropouts (e.g. model or impute them) "
            "before fitting; complete-case analysis can bias the drug effect"
        )
    if not set(df["treated"].unique()) <= {0, 1}:
        raise ValueError("treated must be coded 0 (placebo) / 1 (drug)")
    if not ((df["group"] == "drug").astype(int) == df["treated"]).all():
        raise ValueError("group and treated columns disagree")
    if not df["patient_id"].is_unique:
        raise ValueError("patient_id must be unique (one row per patient)")
    return df

# --------------------------------------------------------------------------------------
# 1. Synthetic data
# --------------------------------------------------------------------------------------

# Ground truth used ONLY to generate the synthetic data (and to check parameter recovery).
# Generative story (all in mmHg, systolic blood pressure = SBP):
#   * each patient has a "usual" SBP level, varying between people;
#   * a single clinic reading = usual level + day-to-day measurement noise;
#   * only patients whose screening reading is 140-179 mmHg are enrolled (hypertensive,
#     but not severe enough to be excluded) -> this selection creates regression to the mean;
#   * 1:1 randomization to drug or placebo;
#   * follow-up reading = usual level + placebo drift + (drug effect, varying a little
#     between patients, if on drug) + fresh measurement noise.
TRUTH = {
    "usual_sbp_mean": 150.0,  # population mean of usual SBP in the screened population
    "usual_sbp_sd": 12.0,  # between-patient SD of usual SBP
    "measurement_sd": 7.0,  # visit-to-visit noise of a single clinic reading
    "placebo_drift": -2.0,  # placebo / lifestyle-advice effect common to both arms
    "treatment_effect": -8.0,  # AVERAGE drug effect vs placebo (the estimand)
    "treatment_effect_sd": 3.0,  # patient-to-patient variation in drug response
    "enrol_lower": 140.0,
    "enrol_upper": 180.0,
}


def simulate_trial(seed: int, n_per_arm: int = 80, truth: dict | None = None):
    """Simulate a two-arm randomized pre/post blood-pressure trial.

    Returns
    -------
    df : DataFrame with patient_id, group ("drug"/"placebo"), treated (0/1),
         sbp_pre, sbp_post (mmHg, 1 decimal, as from an averaged automated reading).
    truth : dict of the generating values plus the implied ANCOVA slope.
    """
    t = dict(TRUTH if truth is None else truth)
    rng = np.random.default_rng(seed)
    n = 2 * n_per_arm

    # screen patients until n are eligible (rejection sampling == enrolment criterion)
    usual, pre = [], []
    while len(pre) < n:
        u = rng.normal(t["usual_sbp_mean"], t["usual_sbp_sd"], size=4 * n)
        p = u + rng.normal(0, t["measurement_sd"], size=u.size)
        keep = (p >= t["enrol_lower"]) & (p < t["enrol_upper"])
        usual.extend(u[keep])
        pre.extend(p[keep])
    usual = np.asarray(usual[:n])
    pre = np.asarray(pre[:n])

    # 1:1 randomization: exactly n_per_arm in each arm, order shuffled
    treated = rng.permutation(np.repeat([0, 1], n_per_arm))

    drug_response = rng.normal(t["treatment_effect"], t["treatment_effect_sd"], size=n)
    post = (
        usual
        + t["placebo_drift"]
        + treated * drug_response
        + rng.normal(0, t["measurement_sd"], size=n)
    )

    df = pd.DataFrame(
        {
            "patient_id": [f"P{i + 1:03d}" for i in range(n)],
            "group": np.where(treated == 1, "drug", "placebo"),
            "treated": treated.astype(int),
            "sbp_pre": np.round(pre, 1),
            "sbp_post": np.round(post, 1),
        }
    )

    # Implied regression of post on pre (selection on pre does not change E[usual | pre]):
    var_u, var_e = t["usual_sbp_sd"] ** 2, t["measurement_sd"] ** 2
    t["implied_baseline_slope"] = var_u / (var_u + var_e)
    t["implied_residual_sd_placebo"] = float(np.sqrt(var_u * var_e / (var_u + var_e) + var_e))
    t["implied_residual_sd_drug"] = float(
        np.sqrt(var_u * var_e / (var_u + var_e) + var_e + t["treatment_effect_sd"] ** 2)
    )
    t["seed"] = seed
    t["n_per_arm"] = n_per_arm
    return df, t


# --------------------------------------------------------------------------------------
# 2. Prior elicitation helpers (PreliZ maximum-entropy elicitation)
# --------------------------------------------------------------------------------------


def normal_from_range(lower: float, upper: float, mass: float = 0.95) -> tuple[float, float]:
    """Maximum-entropy Normal with `mass` probability between lower and upper."""
    dist = pz.Normal()
    pz.maxent(dist, lower=lower, upper=upper, mass=mass, plot=False)
    return float(dist.mu), float(dist.sigma)


def gamma_from_range(lower: float, upper: float, mass: float = 0.95) -> tuple[float, float]:
    """Maximum-entropy Gamma (alpha, beta=rate) with `mass` probability in [lower, upper]."""
    dist = pz.Gamma()
    pz.maxent(dist, lower=lower, upper=upper, mass=mass, plot=False)
    return float(dist.alpha), float(dist.beta)


# --------------------------------------------------------------------------------------
# 3. The model
# --------------------------------------------------------------------------------------


def build_ancova(
    df: pd.DataFrame,
    priors: dict,
    baseline_slope_fixed: float | None = None,
    sigma_by_arm: bool = False,
) -> pm.Model:
    """Bayesian ANCOVA for a pre/post randomized trial.

    sbp_post_i ~ Normal(intercept + baseline_slope * (sbp_pre_i - mean_pre)
                        + treatment_effect * treated_i, sigma)

    priors: dict with keys
        intercept=(mu, sd), baseline_slope=(mu, sd), treatment_effect=(mu, sd),
        sigma=(alpha, beta)  [Gamma, rate parametrization]
    baseline_slope_fixed: if given (e.g. 1.0), the slope is fixed -> "change-score" model.
    sigma_by_arm: if True, each arm gets its own residual SD (same prior for both).
    """
    pre_center = float(df["sbp_pre"].mean())
    coords = {"patient": df["patient_id"].to_numpy()}
    if sigma_by_arm:
        coords["arm"] = ["placebo", "drug"]
    with pm.Model(coords=coords) as model:
        # --- data containers (swap with pm.set_data for counterfactual predictions) ---
        pre_c = pm.Data("sbp_pre_centered", df["sbp_pre"].to_numpy() - pre_center, dims="patient")
        treated = pm.Data("treated", df["treated"].to_numpy().astype(float), dims="patient")

        # --- priors (justifications live in elicit_priors.py and the report) ---
        intercept = pm.Normal("intercept", *priors["intercept"])
        if baseline_slope_fixed is None:
            slope = pm.Normal("baseline_slope", *priors["baseline_slope"])
        else:
            slope = baseline_slope_fixed
        tau = pm.Normal("treatment_effect", *priors["treatment_effect"])
        if sigma_by_arm:
            sigma_arm = pm.Gamma(
                "sigma", alpha=priors["sigma"][0], beta=priors["sigma"][1], dims="arm"
            )
            # treated is 0/1 -> index 0 = placebo, 1 = drug
            sigma = sigma_arm[treated.astype("int64")]
        else:
            sigma = pm.Gamma("sigma", alpha=priors["sigma"][0], beta=priors["sigma"][1])

        mu = intercept + slope * pre_c + tau * treated
        pm.Normal(
            "sbp_post",
            mu=mu,
            sigma=sigma,
            observed=df["sbp_post"].to_numpy(),
            shape=pre_c.shape,
            dims="patient",
        )
    model.pre_center = pre_center  # stash for later use
    return model


# --------------------------------------------------------------------------------------
# 4. Posterior summaries
# --------------------------------------------------------------------------------------


def expected_share_below(
    posterior,
    pre_centered,
    treated: int,
    threshold: float = 140.0,
    baseline_slope_fixed: float | None = None,
):
    """Posterior draws of the EXPECTED share of patients with follow-up SBP < threshold.

    For each posterior draw: mean over patients of P(SBP_post < threshold | mu_i, sigma),
    with every patient set to `treated` (1 = all on drug, 0 = all on placebo).
    Using the expected probability (Normal CDF), not one simulated reading per patient,
    keeps unidentified reading-to-reading noise out of drug-vs-placebo contrasts.
    """
    import xarray as xr
    from scipy import special

    pre = xr.DataArray(np.asarray(pre_centered, float), dims="patient")
    slope = (posterior["baseline_slope"] if baseline_slope_fixed is None
             else baseline_slope_fixed)
    mu = posterior["intercept"] + slope * pre + posterior["treatment_effect"] * treated
    sigma = posterior["sigma"]
    if "arm" in sigma.dims:
        sigma = sigma.sel(arm="drug" if treated == 1 else "placebo")
    z = (threshold - mu) / sigma
    return (0.5 * (1 + special.erf(z / np.sqrt(2)))).mean("patient")


def prob_below(draws, threshold: float) -> float:
    """Posterior probability that the quantity is below `threshold`."""
    return float(np.mean(np.asarray(draws).ravel() < threshold))


def eti(draws, prob: float = 0.89) -> tuple[float, float]:
    """Equal-tailed interval holding `prob` of the posterior mass."""
    tail = (1 - prob) / 2
    lo, hi = np.quantile(np.asarray(draws).ravel(), [tail, 1 - tail])
    return float(lo), float(hi)


def natural_frequency(p: float) -> str:
    """Plain-language 'X in 100' wording for a probability."""
    if p > 0.99:
        return "more than 99 in 100"
    if p < 0.01:
        return "fewer than 1 in 100"
    return f"about {round(100 * p)} in 100"
