"""Model builder shared by the prior-predictive, fitting and prediction scripts."""

import json

import numpy as np
import pandas as pd
import pymc as pm

import churn_lib as cl
from config import DATA, FEATURES, RESULTS, TARGET

# Two candidate specifications. Both use the four requested predictors.
#   linear    : all predictors standardized on their raw scale (the literal request)
#   logtenure : tenure enters as log(tenure_months) -- EDA shows churn falling roughly
#               linearly in log-tenure (steep early drop, flattening later), the usual
#               "hazard decreases with tenure" pattern of subscription businesses.
SPECS = {
    "linear": {"log_features": []},
    "logtenure": {"log_features": ["tenure_months"]},
}

# --- Priors (documented) ---
# intercept: log-odds of churn for a customer at the TRAIN-mean predictor values.
#   Domain prior: churn over a typical observation window for subscription products is
#   usually 5-50%. Normal(logit(0.2) = -1.4, 1) puts 94% mass on 3.6%-61.8%.
INTERCEPT_MU, INTERCEPT_SD = -1.4, 1.0
# beta: log-odds change per 1 SD of each (standardized) predictor. Normal(0, 1) keeps
#   per-SD odds ratios mostly within 1/7..7 (94%: |beta| < 1.9) -- strong but plausible
#   behavioural effects -- and rules out near-deterministic churn. Chosen over the
#   generic Normal(0, 1.5) after the prior predictive check in 02_prior_predictive.py.
BETA_SD = 1.0


def load_split():
    df = pd.read_csv(DATA / "churn.csv")
    split = pd.read_csv(DATA / "split.csv")
    df = df.merge(split, on="customer_id", validate="one_to_one")
    train = df[df["set"] == "train"].reset_index(drop=True)
    test = df[df["set"] == "test"].reset_index(drop=True)
    return train, test


def fit_standardizer(train, spec_name):
    st = cl.Standardizer.fit(train, FEATURES, log_features=SPECS[spec_name]["log_features"])
    with open(RESULTS / f"standardizer_{spec_name}.json", "w") as fh:
        json.dump(st.to_dict(), fh, indent=2)
    return st


def build_model(X: np.ndarray, y: np.ndarray, customer_ids, beta_sd: float = BETA_SD) -> pm.Model:
    coords = {"customer": list(customer_ids), "feature": FEATURES}
    with pm.Model(coords=coords) as model:
        # Data containers: swap in new customers later with pm.set_data
        X_data = pm.Data("X", X, dims=("customer", "feature"))

        intercept = pm.Normal("intercept", mu=INTERCEPT_MU, sigma=INTERCEPT_SD)
        beta = pm.Normal("beta", mu=0.0, sigma=beta_sd, dims="feature")

        eta = intercept + pm.math.dot(X_data, beta)
        # Per-customer churn probability. Excluded from the MCMC trace (var_names) to
        # keep the file small; recomputed by sample_posterior_predictive when needed.
        pm.Deterministic("churn_prob", pm.math.invlogit(eta), dims="customer")

        # Data model: each customer churns (1) or not (0) with their own probability
        pm.Bernoulli(TARGET, logit_p=eta, observed=y, shape=X_data.shape[0], dims="customer")
    return model


def design(df, st):
    return st.transform(df), df[TARGET].to_numpy().astype(int), df["customer_id"].to_numpy()
