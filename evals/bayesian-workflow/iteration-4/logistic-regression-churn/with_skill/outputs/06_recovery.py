"""Ground-truth recovery check -- possible only because the data are SYNTHETIC.

This is the first and only script that reads data/ground_truth.json. It checks:
1. Parameters: are the true coefficients (mapped onto the model's standardized scale)
   inside the 89% ETIs of the log-tenure model? (one dataset -- a sanity check, not SBC)
2. Probabilities: how close are the posterior-mean churn probabilities of the 1,000 test
   customers to their TRUE churn probabilities, for both specifications?
"""

import json

import numpy as np
import pandas as pd
import xarray as xr

import churn_lib as cl
from config import DATA, RESULTS
from model import load_split

truth = json.load(open(DATA / "ground_truth.json"))["truth"]
_, test = load_split()
p_true = cl.invlogit(cl.true_linear_predictor(test, truth))
out = {}

# ------------------------------------------------------------- 1. parameters
st = cl.Standardizer.from_dict(json.load(open(RESULTS / "standardizer_logtenure.json")))
b0_true, beta_true = cl.truth_on_model_scale(truth, st)
post = xr.open_datatree(RESULTS / "logtenure" / "inference_data.nc").posterior.load()
rows = []
for name, true_val, draws in [("intercept", b0_true, post["intercept"])] + [
    (f"beta[{f}]", beta_true[j], post["beta"].sel(feature=f)) for j, f in enumerate(st.features)
]:
    lo, hi = draws.quantile([0.055, 0.945]).values
    rows.append({"parameter": name, "true_on_model_scale": true_val, "post_mean": float(draws.mean()),
                 "post_sd": float(draws.std()), "eti89_low": lo, "eti89_high": hi,
                 "inside_eti89": bool(lo <= true_val <= hi),
                 "z": float((draws.mean() - true_val) / draws.std())})
rec = pd.DataFrame(rows)
rec.round(4).to_csv(RESULTS / "recovery_parameters.csv", index=False)
print(rec.round(3).to_string())
out["parameters"] = rec.round(4).to_dict(orient="records")
out["n_inside_eti89"] = int(rec["inside_eti89"].sum())

# ---------------------------------------------------------- 2. probabilities
for spec in ["linear", "logtenure"]:
    pr = pd.read_csv(RESULTS / spec / "predictions_test.csv")
    assert (pr["customer_id"].to_numpy() == test["customer_id"].to_numpy()).all()
    err = pr["p_churn_mean"].to_numpy() - p_true
    inside = (pr["p_churn_eti89_low"] <= p_true) & (p_true <= pr["p_churn_eti89_high"])
    new = test["tenure_months"].to_numpy() <= 3
    out[f"prob_recovery_{spec}"] = {
        "mae_pp": float(np.abs(err).mean() * 100),
        "rmse_pp": float(np.sqrt((err**2).mean()) * 100),
        "max_abs_err_pp": float(np.abs(err).max() * 100),
        "mean_err_tenure_le3_pp": float(err[new].mean() * 100),
        "n_tenure_le3": int(new.sum()),
        "share_true_p_inside_eti89": float(inside.mean()),
    }
    print(spec, out[f"prob_recovery_{spec}"])

with open(RESULTS / "recovery.json", "w") as fh:
    json.dump(out, fh, indent=2, default=float)
