"""Held-out evaluation (1,000 test customers never used in fitting), predictions with
uncertainty, interpretable effect sizes and example customer profiles.

All predictions go through pm.set_data + pm.sample_posterior_predictive(predictions=True).
Point predictions are posterior MEANS of the churn probability (never medians).
"""

import json
import warnings

import arviz_plots as azp
import arviz_stats as azs
import numpy as np
import pandas as pd
import pymc as pm
import xarray as xr

import churn_lib as cl
from config import FEATURES, RESULTS, TARGET, rng_for
from model import build_model, design, load_split

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

train, test = load_split()
SPECS = ["linear", "logtenure"]
FINAL = "logtenure"


def load(spec):
    idata = xr.open_datatree(RESULTS / spec / "inference_data.nc").load()
    st = cl.Standardizer.from_dict(json.load(open(RESULTS / f"standardizer_{spec}.json")))
    return idata, st


def predict(spec, idata, st, df_new, tag, var_names=("churn_prob", "churned")):
    """Posterior predictive for new customers (standardized with TRAIN statistics)."""
    X_tr, y_tr, ids_tr = design(train, st)
    X_new = st.transform(df_new)
    new_ids = df_new["customer_id"].to_numpy() if "customer_id" in df_new else df_new.index.to_numpy()
    with build_model(X_tr, y_tr, ids_tr) as m:
        pm.set_data({"X": X_new}, coords={"customer": new_ids})
        pred = pm.sample_posterior_predictive(
            idata, var_names=list(var_names), predictions=True,
            random_seed=rng_for(f"pred-{spec}-{tag}"), progressbar=False,
        )
    assert pred.predictions["churn_prob"].sizes["customer"] == len(df_new)
    return pred, X_new


out = {}
heldout = {}
y_test = test[TARGET].to_numpy()

# ------------------------------------------------------------- base-rate baseline
base_rate = train[TARGET].mean()
heldout["baseline_train_rate"] = {
    "logscore": cl.pointwise_log_score(np.full((1, len(test)), base_rate), y_test),
    "brier": cl.pointwise_brier(np.full(len(test), base_rate), y_test),
    "p": np.full(len(test), base_rate),
}

for spec in SPECS:
    idata, st = load(spec)
    pred, X_new = predict(spec, idata, st, test, "test")
    prob = pred.predictions["churn_prob"]  # (chain, draw, customer)

    # ---- PARITY CHECK (silent-failure point b): predictions must be recomputed from
    # the TEST design matrix, not reused from training. Compare a few draws by hand.
    post = idata.posterior
    for c, dr in [(0, 0), (1, 123), (3, 499)]:
        b0 = float(post["intercept"].sel(chain=c, draw=dr))
        b = post["beta"].sel(chain=c, draw=dr).values
        manual = cl.invlogit(b0 + X_new @ b)
        np.testing.assert_allclose(prob.sel(chain=c, draw=dr).values, manual, rtol=1e-6)
    assert not np.allclose(prob.isel(chain=0, draw=0).values[:50],
                           cl.invlogit(float(post["intercept"][0, 0]) + design(train, st)[0][:50] @ post["beta"][0, 0].values))

    draws = prob.stack(s=("chain", "draw")).transpose("s", "customer").values
    p_mean = cl.posterior_mean_prob(draws)
    heldout[spec] = {
        "logscore": cl.pointwise_log_score(draws, y_test),
        "brier": cl.pointwise_brier(p_mean, y_test),
        "p": p_mean,
    }

    # Held-out calibration curve (PAVA) with ArviZ: predictions vs. the held-out outcomes
    dt = xr.DataTree.from_dict({
        "posterior_predictive": xr.Dataset({TARGET: pred.predictions[TARGET]}),
        "observed_data": xr.Dataset({TARGET: ("customer", y_test)},
                                    coords={"customer": pred.predictions.customer.values}),
    })
    azp.plot_ppc_pava(dt).savefig(RESULTS / spec / "heldout_calibration_pava.png")

    eti = prob.quantile([0.055, 0.945], dim=("chain", "draw"))
    preds_df = test[["customer_id", *FEATURES, TARGET]].copy()
    preds_df["p_churn_mean"] = p_mean
    preds_df["p_churn_sd"] = draws.std(axis=0)
    preds_df["p_churn_eti89_low"] = eti.sel(quantile=0.055).values
    preds_df["p_churn_eti89_high"] = eti.sel(quantile=0.945).values
    preds_df.round(6).to_csv(RESULTS / spec / "predictions_test.csv", index=False)
    w_spec = (preds_df["p_churn_eti89_high"] - preds_df["p_churn_eti89_low"]) * 100
    out.setdefault("test_eti89_width_pp_by_model", {})[spec] = {"median": float(w_spec.median()), "q90": float(w_spec.quantile(0.9)), "max": float(w_spec.max())}
    if spec == FINAL:
        preds_df.round(4).to_csv(RESULTS / "predictions_test.csv", index=False)
        final_idata, final_st = idata, st
        test_prob_draws = prob

# ------------------------------------------------------------ held-out metrics
metrics = {}
for name, h in heldout.items():
    metrics[name] = {
        "mean_log_score": float(h["logscore"].mean()),
        "mean_brier": float(h["brier"].mean()),
        "auc": cl.auc(h["p"], y_test) if name != "baseline_train_rate" else 0.5,
    }
comparisons = {}
for a, b in [("logtenure", "linear"), ("logtenure", "baseline_train_rate"), ("linear", "baseline_train_rate")]:
    d_ls, se_ls = cl.paired_diff(heldout[a]["logscore"], heldout[b]["logscore"])
    d_br, se_br = cl.paired_diff(heldout[a]["brier"], heldout[b]["brier"])
    comparisons[f"{a} - {b}"] = {
        "mean_log_score_diff": d_ls, "se": se_ls, "z": d_ls / se_ls,
        "sum_log_score_diff": d_ls * len(test), "sum_se": se_ls * len(test),
        "mean_brier_diff": d_br, "brier_se": se_br, "brier_z": d_br / se_br,
    }
# AUC difference via paired bootstrap over test customers
rng = rng_for("auc-bootstrap")
boot = []
for _ in range(2000):
    i = rng.integers(0, len(test), len(test))
    boot.append(cl.auc(heldout["logtenure"]["p"][i], y_test[i]) - cl.auc(heldout["linear"]["p"][i], y_test[i]))
comparisons["logtenure - linear"]["auc_diff"] = metrics["logtenure"]["auc"] - metrics["linear"]["auc"]
comparisons["logtenure - linear"]["auc_diff_boot_se"] = float(np.std(boot, ddof=1))

# Held-out decile calibration table (final model)
pt = pd.DataFrame({"p": heldout[FINAL]["p"], "y": y_test})
pt["decile"] = pd.qcut(pt["p"], 10, labels=False)
calib_table = pt.groupby("decile").agg(n=("y", "size"), mean_pred=("p", "mean"), obs_rate=("y", "mean")).round(4)
calib_table.to_csv(RESULTS / "heldout_calibration_deciles.csv")

# Where does the held-out log-score gain of log-tenure over linear come from?
gain = heldout["logtenure"]["logscore"] - heldout["linear"]["logscore"]
ten = test["tenure_months"].to_numpy()
groups = {"tenure<=3": ten <= 3, "4-11": (ten >= 4) & (ten <= 11), "12-47": (ten >= 12) & (ten <= 47), "tenure>=48": ten >= 48}
decomp = {g: {"n": int(m.sum()), "share_of_customers": float(m.mean()), "sum_gain": float(gain[m].sum()),
              "share_of_total_gain": float(gain[m].sum() / gain.sum()),
              "mean_abs_prob_diff_pp": float(np.abs(heldout["logtenure"]["p"][m] - heldout["linear"]["p"][m]).mean() * 100)}
          for g, m in groups.items()}
decomp["share_customers_prob_diff_gt_3pp"] = float((np.abs(heldout["logtenure"]["p"] - heldout["linear"]["p"]) > 0.03).mean())
single_se = {name: float(h["logscore"].std(ddof=1) / np.sqrt(len(test))) for name, h in heldout.items()}

out["heldout"] = {"n_test": len(test), "test_churn_rate": float(y_test.mean()), "train_churn_rate": float(base_rate),
                  "metrics": metrics, "comparisons": comparisons,
                  "single_model_mean_log_score_se": single_se, "gain_decomposition_by_tenure": decomp}

# --------------------------------------------- LOO comparison, unrounded numbers
cmp = azs.compare({s: load(s)[0] for s in SPECS}, round_to="none")
out["loo_compare_unrounded"] = json.loads(cmp.to_json(orient="index", default_handler=str))

# ----------------------------------------------- interpretable effects (final)
post = final_idata.posterior
sd = final_st.sd
units = {  # (label, change on the model's transformed scale before standardizing)
    "age": ("+10 years of age", 10.0),
    "tenure_months": ("doubling of tenure", np.log(2.0)),
    "monthly_spend": ("+$10 monthly spend", 10.0),
    "support_tickets_last_90d": ("+1 support ticket (last 90d)", 1.0),
}
effects = []
for f, (label, delta) in units.items():
    logor = post["beta"].sel(feature=f) * delta / sd[f]
    orr = np.exp(logor)
    q = orr.quantile([0.055, 0.945]).values
    effects.append({"feature": f, "change": label, "odds_ratio_mean": float(orr.mean()),
                    "or_eti89_low": float(q[0]), "or_eti89_high": float(q[1]),
                    "P(odds_ratio>1)": float((orr > 1).mean())})

# Average predictive difference on the probability scale over the TRAINING population
base_pred, _ = predict(FINAL, final_idata, final_st, train, "apd-base", var_names=("churn_prob",))
p0 = base_pred.predictions["churn_prob"]
for e in effects:
    f = e["feature"]
    shifted = train.copy()
    if f == "tenure_months":
        shifted[f] = shifted[f] * 2
    else:
        shifted[f] = shifted[f] + units[f][1]
    p1 = predict(FINAL, final_idata, final_st, shifted, f"apd-{f}", var_names=("churn_prob",))[0].predictions["churn_prob"]
    apd = (p1.values - p0.values).mean(axis=-1) * 100  # percentage points, per draw
    e["avg_change_pp_mean"] = float(apd.mean())
    e["avg_change_pp_eti89"] = [float(v) for v in np.quantile(apd, [0.055, 0.945])]
extrap = {"age": float((train["age"] + 10 > train["age"].max()).mean()),
          "tenure_months": float((train["tenure_months"] * 2 > train["tenure_months"].max()).mean()),
          "monthly_spend": float((train["monthly_spend"] + 10 > train["monthly_spend"].max()).mean()),
          "support_tickets_last_90d": float((train["support_tickets_last_90d"] + 1 > train["support_tickets_last_90d"].max()).mean())}
for e in effects:
    e["share_train_shifted_beyond_observed_max"] = extrap[e["feature"]]
pd.DataFrame(effects).round(4).to_csv(RESULTS / "effects.csv", index=False)
out["effects"] = effects

# ----------------------------------------------------- example customer profiles
profiles = pd.DataFrame(
    [
        ("A: new, high spend, 3 tickets", 28, 2, 95.0, 3),
        ("B: new, typical spend, 0 tickets", 40, 2, 55.0, 0),
        ("C: 1 year, typical, 0 tickets", 43, 12, 55.0, 0),
        ("D: 4 years, 0 tickets", 55, 48, 65.0, 0),
        ("E: 4 years, 4 tickets", 55, 48, 65.0, 4),
    ],
    columns=["profile", *FEATURES],
).set_index("profile")
prof_pred, _ = predict(FINAL, final_idata, final_st, profiles, "profiles", var_names=("churn_prob",))
pp = prof_pred.predictions["churn_prob"]
q = pp.quantile([0.055, 0.25, 0.75, 0.945], dim=("chain", "draw"))
prof_out = profiles.copy()
prof_out["p_churn_mean"] = pp.mean(("chain", "draw")).values
prof_out["eti50_low"] = q.sel(quantile=0.25).values
prof_out["eti50_high"] = q.sel(quantile=0.75).values
prof_out["eti89_low"] = q.sel(quantile=0.055).values
prof_out["eti89_high"] = q.sel(quantile=0.945).values
prof_out.round(4).to_csv(RESULTS / "example_profiles.csv")
out["profiles"] = prof_out.round(4).reset_index().to_dict(orient="records")
azp.plot_forest(prof_pred, group="predictions", var_names=["churn_prob"], combined=True,
                ci_probs=[0.5, 0.89], labels=["customer"]).savefig(RESULTS / "example_profiles.png")

# Uncertainty spread across the test set (final model)
w = (test_prob_draws.quantile(0.945, dim=("chain", "draw")) - test_prob_draws.quantile(0.055, dim=("chain", "draw")))
out["test_eti89_width_pp"] = {"median": float(w.median() * 100), "q90": float(w.quantile(0.9) * 100),
                              "max": float(w.max() * 100)}

with open(RESULTS / "heldout_and_predictions.json", "w") as fh:
    json.dump(out, fh, indent=2, default=float)
print(json.dumps(out, indent=2, default=float))
print(calib_table)
