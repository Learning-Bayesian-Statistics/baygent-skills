"""Step 4: prior sensitivity, effect sizes, scenario predictions and spike attribution.

Main model: negbin_ext (chosen in the report from residual checks + LOO; see criticism.json).
negbin is re-summarised alongside so the release effect can be compared across models.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import arviz as az  # noqa: E402
import arviz_plots as azp  # noqa: E402
import arviz_stats as azs  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pymc as pm  # noqa: E402

import tickets as tk  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "support-tickets-negbin"
MAIN = "negbin_ext"
SPIKE = 40
SEED = sum(map(ord, "support-tickets-scenarios"))
rng = np.random.default_rng(SEED)
PARAMS = {
    "negbin": ["intercept", "dow_effect", "beta_release", "overdispersion"],
    "negbin_ext": ["intercept", "dow_effect", "beta_release", "beta_post_release",
                   "beta_trend", "overdispersion"],
}

df = tk.add_features(pd.read_csv(HERE / "data" / "tickets.csv", parse_dates=["date"]))
truth = json.loads((HERE / "data" / "true_params.json").read_text())
idatas = {k: az.from_netcdf(RESULTS / k / "inference_data.nc") for k in PARAMS}
out = {}


def eti(x, prob=0.89):
    lo, hi = np.quantile(np.asarray(x).ravel(), [(1 - prob) / 2, 1 - (1 - prob) / 2])
    return [round(float(lo), 3), round(float(hi), 3)]


def describe(x, digits=3):
    x = np.asarray(x).ravel()
    return {"mean": round(float(x.mean()), digits), "sd": round(float(x.std()), digits),
            "eti89": eti(x), "p_gt_0": round(float((x > 0).mean()), 4)}


# ------------------------------------------------------------------ prior sensitivity
for kind, params in PARAMS.items():
    ps = azs.psense_summary(idatas[kind], var_names=params)
    ps.to_json(RESULTS / kind / "psense.json", orient="index")
    out.setdefault("psense", {})[kind] = json.loads(ps.to_json(orient="index"))
    print(kind, "\n", ps)
azp.plot_psense_dist(idatas[MAIN], var_names=PARAMS[MAIN])
plt.gcf().savefig(RESULTS / MAIN / "psense.png", dpi=100, bbox_inches="tight")
plt.close("all")

# ------------------------------------------------------------------ effects as multipliers
t_mean, t_sd = tk.time_scaling(len(df))
window_sd = (len(df) - 1) / t_sd  # length of the 180-day window in time-SD units
for kind in PARAMS:
    post = idatas[kind].posterior
    eff = {
        "baseline_avg_day_no_release": describe(np.exp(post["intercept"]), 2),
        "release_multiplier": describe(np.exp(post["beta_release"]), 2),
        "beta_release": describe(post["beta_release"]),
        "nb_alpha": describe(post["nb_alpha"], 2),
        "overdispersion": describe(post["overdispersion"]),
        "dow_multiplier": {
            d: describe(np.exp(post["dow_effect"].sel(dow=d)), 3) for d in tk.DOW_LABELS
        },
    }
    if kind == "negbin_ext":
        eff["post_release_multiplier"] = describe(np.exp(post["beta_post_release"]), 2)
        eff["beta_post_release"] = describe(post["beta_post_release"])
        eff["growth_over_window_multiplier"] = describe(
            np.exp(post["beta_trend"] * window_sd), 3)
        eff["beta_trend"] = describe(post["beta_trend"])
    out.setdefault("effects", {})[kind] = eff

# Weekend vs weekday contrast (main model), on the multiplier scale.
dow = idatas[MAIN].posterior["dow_effect"]
wkend = np.exp(dow.sel(dow=["Sat", "Sun"]).mean("dow") - dow.sel(
    dow=["Mon", "Tue", "Wed", "Thu", "Fri"]).mean("dow"))
out["effects"][MAIN]["weekend_vs_weekday_multiplier"] = describe(wkend, 3)

# ------------------------------------------------------------------ scenario predictions
# Current level = last observed day of the window (time trend evaluated "today").
model = tk.build_model(df, MAIN)
idata = idatas[MAIN]

# Red-team check 3: re-predicting the OBSERVED design via set_data must reproduce the in-sample
# quantities. mu is deterministic given the draws -> must match to float precision; tickets
# are stochastic -> must match within Monte Carlo error.
with model:
    tk.set_scenario_data(model, df)
    re_pred = pm.sample_posterior_predictive(
        idata, var_names=["mu", "tickets"], predictions=True, random_seed=rng, progressbar=False)
mu_in = idata.posterior["mu"].mean(("chain", "draw")).values
mu_re = re_pred.predictions["mu"].mean(("chain", "draw")).values
y_in = idata.posterior_predictive["tickets"]
y_re = re_pred.predictions["tickets"]
n_s = y_in.sizes["chain"] * y_in.sizes["draw"]
mcse = np.sqrt((y_in.var(("chain", "draw")).values + y_re.var(("chain", "draw")).values) / n_s)
z = (y_in.mean(("chain", "draw")).values - y_re.mean(("chain", "draw")).values) / mcse
out["redteam_setdata_check"] = {
    "mu_max_abs_rel_diff": float(np.max(np.abs(mu_re - mu_in) / mu_in)),
    "tickets_mean_diff_max_abs_z": round(float(np.max(np.abs(z))), 2),
    "share_abs_z_gt_3": round(float((np.abs(z) > 3).mean()), 4),
    "pass_bar": "mu rel diff < 1e-6 and share |z|>3 consistent with chance (<= 1-2%)",
}

grid = tk.scenario_grid(time_std=float(df["time_std"].iloc[-1]))
labels = [f"{d} / {'release' if r else 'no release'}" for d, r in
          zip(grid["day_of_week"], grid["release"])]
with model:
    tk.set_scenario_data(model, grid, day_labels=labels)
    preds = pm.sample_posterior_predictive(
        idata, var_names=["mu", "tickets"], predictions=True, random_seed=rng, progressbar=False)
preds.to_netcdf(RESULTS / MAIN / "scenario_predictions.nc")

alpha_draws = idata.posterior["nb_alpha"]
rows = []
for i, lab in enumerate(labels):
    mu_s = preds.predictions["mu"].isel(day=i)
    y_s = preds.predictions["tickets"].isel(day=i)
    a_b = alpha_draws.broadcast_like(mu_s)
    rows.append({
        "scenario": lab,
        "day_of_week": grid["day_of_week"][i],
        "release": int(grid["release"][i]),
        "expected_tickets_mean": round(float(mu_s.mean()), 1),
        "expected_tickets_eti89": eti(mu_s, 0.89),
        "predicted_count_eti89": eti(y_s, 0.89),
        f"p_ge_{SPIKE}": round(tk.nb_prob_at_least(mu_s.values, a_b.values, SPIKE), 4),
        f"p_ge_{SPIKE}_mc_check": round(float((y_s >= SPIKE).mean()), 4),
        "p_ge_30": round(tk.nb_prob_at_least(mu_s.values, a_b.values, 30), 4),
    })
scen = pd.DataFrame(rows)
scen.to_csv(RESULTS / "scenario_predictions.csv", index=False)
out["scenarios"] = rows
print(scen.to_string())

# Weekday averages (Mon-Fri) of the spike probability, release vs not.
wk = scen[scen["day_of_week"].isin(["Mon", "Tue", "Wed", "Thu", "Fri"])]
out["weekday_avg_p_ge_40"] = {
    "release": round(float(wk.loc[wk["release"] == 1, f"p_ge_{SPIKE}"].mean()), 4),
    "no_release": round(float(wk.loc[wk["release"] == 0, f"p_ge_{SPIKE}"].mean()), 4),
}

# Scenario figure through ArviZ (labels carried by the `day` coordinate).
azp.plot_forest(preds, group="predictions", var_names=["mu"], combined=True,
                labels=["day"])
fig = plt.gcf()
fig.suptitle("Expected tickets by day of week and release (current level, 89% ETI)", y=1.02)
fig.savefig(RESULTS / "scenario_expected_tickets.png", dpi=110, bbox_inches="tight")
plt.close("all")

# ------------------------------------------------------------------ spike attribution
res = pd.read_csv(RESULTS / MAIN / "residuals.csv", parse_dates=["date"])
mu_post = idata.posterior["mu"]
spikes = []
for _, r in res[res["tickets"] >= SPIKE].iterrows():
    d = r["date"].strftime("%Y-%m-%d")
    mu_d = mu_post.sel(day=d)
    a_b = alpha_draws.broadcast_like(mu_d)
    spikes.append({
        "date": d, "day_of_week": r["day_of_week"], "release": int(r["release"]),
        "post_release": int(r["post_release"]), "tickets": int(r["tickets"]),
        "expected_tickets_mean": round(float(mu_d.mean()), 1),
        "expected_tickets_eti89": eti(mu_d),
        "p_ge_40_given_this_day": round(tk.nb_prob_at_least(mu_d.values, a_b.values, SPIKE), 4),
        "loo_pit": round(float(r["loo_pit"]), 4),
        "pareto_k": round(float(r["pareto_k"]), 3),
    })
out["observed_spike_days"] = spikes
out["n_spike_days"] = len(spikes)
out["n_spike_days_on_release"] = int(sum(s["release"] for s in spikes))
pd.DataFrame(spikes).to_csv(RESULTS / "spike_days.csv", index=False)

# ------------------------------------------------------------------ parameter recovery (synthetic)
post = idata.posterior
true_vals = {
    "intercept": truth["intercept"],
    "beta_release": truth["beta_release"],
    "beta_post_release": truth["beta_post_release"],
    "beta_trend": truth["beta_trend"],
    "overdispersion": truth["overdispersion"],
    **{f"dow_effect[{d}]": v for d, v in truth["dow_effect"].items()},
}
recovery = {}
for name, tv in true_vals.items():
    if name.startswith("dow_effect["):
        draws = post["dow_effect"].sel(dow=name[11:-1])
    else:
        draws = post[name]
    lo, hi = eti(draws)
    recovery[name] = {"true": round(tv, 3), "post_mean": round(float(draws.mean()), 3),
                      "eti89": [lo, hi], "inside": bool(lo <= tv <= hi)}
out["parameter_recovery"] = recovery
out["parameter_recovery_inside_share"] = round(
    float(np.mean([v["inside"] for v in recovery.values()])), 3)

(RESULTS / "interpretation.json").write_text(json.dumps(out, indent=2, default=str))
print(json.dumps({k: out[k] for k in ["effects", "redteam_setdata_check", "weekday_avg_p_ge_40",
                                      "observed_spike_days", "parameter_recovery"]},
                 indent=1, default=str))
