"""PyMC model definitions for the school test-score analysis.

Outcome: student scale score (IRT-type metric, typical student ~60, no hard bounds).

Main model = varying-intercept ("random intercept") Normal model, non-centered.
Comparison models = complete pooling, no pooling, and the main model with a
HalfNormal group-scale prior (prior-family robustness check for the ICC).
"""

import pandas as pd
import pymc as pm

from school_utils import encode_schools

DATA_PATH = "data/school_scores.csv"


def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    idx, schools = encode_schools(df["school"])
    coords = {"school": schools, "student": df["student_id"].to_numpy()}
    return df, idx, coords


def partial_pooling(df, idx, coords, school_sd_prior="gamma", y_as_data=False):
    """Varying intercepts with partial pooling (non-centered).

    school_sd_prior: "gamma" (main analysis) or "halfnormal" (robustness check).
    y_as_data: wrap the outcome in pm.Data (used only by sbc.py to swap datasets
    without recompiling; the likelihood is identical).
    """
    with pm.Model(coords=coords) as model:
        school_idx = pm.Data("school_idx", idx, dims="student")
        y = df["score"].to_numpy()
        if y_as_data:
            y = pm.Data("y_obs", y, dims="student")

        # Grand mean of school means. The scale is built so a typical student scores
        # ~60; Normal(60, 15) keeps 94% of mass in [32, 88] -- any plausible district
        # average -- while ruling out absurd values (negative scores, > 120).
        mu = pm.Normal("mu", mu=60, sigma=15)

        if school_sd_prior == "gamma":
            # Between-school SD. Gamma(2, 0.3): mean 6.7, 94% in [0.9, 17.9] points.
            # A between-school SD > ~18 points (schools routinely 35+ points apart)
            # is implausible on this scale. alpha=2 gives zero density at 0 but rises
            # linearly (boundary-avoiding, Chung et al. 2013), so near-zero values are
            # down-weighted, not excluded; it also removes the funnel's neck.
            sigma_school = pm.Gamma("sigma_school", alpha=2, beta=0.3)
        elif school_sd_prior == "halfnormal":
            # Robustness alternative: mode at 0 (does NOT avoid zero), similar scale.
            sigma_school = pm.HalfNormal("sigma_school", sigma=10)
        else:
            raise ValueError(school_sd_prior)

        # Non-centered school effects: several schools have only 5-8 students, where
        # the centered form produces a funnel between z/theta and sigma_school.
        z_school = pm.Normal("z_school", mu=0, sigma=1, dims="school")
        theta = pm.Deterministic("theta", mu + sigma_school * z_school, dims="school")

        # Within-school (student-level) SD. Gamma(3, 0.2): mean 15, 94% in [3.3, 35];
        # students in one school rarely differ by less than a few points or have an SD
        # above ~35 on this scale. 200 students identify it tightly, so it barely matters.
        sigma_student = pm.Gamma("sigma_student", alpha=3, beta=0.2)

        # Share of total score variance that lies between schools (the ICC).
        pm.Deterministic("icc", sigma_school**2 / (sigma_school**2 + sigma_student**2))

        pm.Normal("score", mu=theta[school_idx], sigma=sigma_student, observed=y, dims="student")
    return model


def complete_pooling(df, idx, coords):
    """One common mean for every school: ignores school membership."""
    with pm.Model(coords=coords) as model:
        mu = pm.Normal("mu", mu=60, sigma=15)  # same justification as above
        sigma_student = pm.Gamma("sigma_student", alpha=3, beta=0.2)
        pm.Normal("score", mu=mu, sigma=sigma_student, observed=df["score"].to_numpy(), dims="student")
    return model


def no_pooling(df, idx, coords):
    """Each school estimated separately: independent fixed priors, no information sharing."""
    with pm.Model(coords=coords) as model:
        school_idx = pm.Data("school_idx", idx, dims="student")
        # Same marginal prior as the grand mean, applied to each school independently.
        theta = pm.Normal("theta", mu=60, sigma=15, dims="school")
        sigma_student = pm.Gamma("sigma_student", alpha=3, beta=0.2)
        pm.Normal(
            "score", mu=theta[school_idx], sigma=sigma_student,
            observed=df["score"].to_numpy(), dims="student",
        )
    return model
