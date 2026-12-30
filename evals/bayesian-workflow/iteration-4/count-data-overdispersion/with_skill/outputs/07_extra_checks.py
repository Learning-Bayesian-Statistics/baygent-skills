"""Step 6: checks prompted by the adversarial review (saved to extra_checks.json).

1. Exact leave-one-out tail probability for the unexplained spike day 2026-07-08, using
   PSIS-LOO weights and exact NB tails (the randomized LOO-PIT from 4,000 draws is too coarse).
2. How much the weekday ranking (Wednesday highest) depends on 2026-07-08: PSIS reweighting.
3. P(Monday is the quietest weekday): how reliable the weekday ordering is.
4. The 300-seed simulator check behind "this dataset's Mondays are unusually quiet".
"""

import json
from pathlib import Path

import arviz as az
import arviz_stats as azs
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import logsumexp

import tickets as tk

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "support-tickets-negbin"
MAIN = "negbin_ext"
DAY = "2026-07-08"
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri"]

idata = az.from_netcdf(RESULTS / MAIN / "inference_data.nc")
post = idata.posterior
loo = azs.loo(idata, pointwise=True)
lw = loo.log_weights
lw = lw["tickets"] if hasattr(lw, "data_vars") else lw
lw_d = lw.sel(day=DAY).transpose("chain", "draw").values.ravel()
w = np.exp(lw_d - logsumexp(lw_d))  # normalized PSIS-LOO weights for leaving out DAY

alpha = post["nb_alpha"].transpose("chain", "draw").values.ravel()
mu_d = post["mu"].sel(day=DAY).transpose("chain", "draw").values.ravel()
p_nb = alpha / (alpha + mu_d)
y_d = int(idata.observed_data["tickets"].sel(day=DAY))
p_ge_y_loo = float(np.sum(w * stats.nbinom.sf(y_d - 1, alpha, p_nb)))
p_ge_y_in = float(np.mean(stats.nbinom.sf(y_d - 1, alpha, p_nb)))
out = {
    "unexplained_day": {
        "date": DAY, "tickets": y_d,
        "pareto_k": round(float(loo.pareto_k.sel(day=DAY)), 3),
        "expected_in_sample": round(float(mu_d.mean()), 2),
        "expected_leave_one_out": round(float(np.sum(w * mu_d)), 2),
        "p_ge_40_in_sample": float(np.mean(stats.nbinom.sf(39, alpha, p_nb))),
        "p_ge_40_leave_one_out": float(np.sum(w * stats.nbinom.sf(39, alpha, p_nb))),
        f"p_ge_{y_d}_in_sample": p_ge_y_in,
        f"p_ge_{y_d}_leave_one_out": p_ge_y_loo,
        "one_in_n_leave_one_out": round(1 / p_ge_y_loo),
        # Under calibration, chance that at least one of 180 days is this far in the tail.
        "p_any_of_180_days_this_extreme": round(1 - (1 - p_ge_y_loo) ** 180, 4),
    }
}

# 2. Weekday ranking with vs without DAY (PSIS reweighting of the same draws).
preds = az.from_netcdf(RESULTS / MAIN / "scenario_predictions.nc")
mu_s = preds.predictions["mu"]
rank = {}
for lab in [f"{d} / release" for d in WEEKDAYS] + [f"{d} / no release" for d in WEEKDAYS]:
    m = mu_s.sel(day=lab).transpose("chain", "draw").values.ravel()
    tail = stats.nbinom.sf(39, alpha, alpha / (alpha + m))
    rank[lab] = {"p_ge_40_all_data": round(float(tail.mean()), 4),
                 "p_ge_40_without_" + DAY: round(float(np.sum(w * tail)), 4)}
dow = {d: post["dow_effect"].sel(dow=d).transpose("chain", "draw").values.ravel()
       for d in tk.DOW_LABELS}
wed_gt_tue = (dow["Wed"] > dow["Tue"]).astype(float)
mon_quietest = (np.vstack([dow[d] for d in WEEKDAYS]).argmin(axis=0) == 0).astype(float)
wed_busiest = (np.vstack([dow[d] for d in WEEKDAYS]).argmax(axis=0) == 2).astype(float)
out["weekday_ranking"] = {
    "scenario_p_ge_40": rank,
    "p_wed_gt_tue": {"all_data": round(wed_gt_tue.mean(), 3),
                     "without_" + DAY: round(float(np.sum(w * wed_gt_tue)), 3)},
    "p_wed_busiest_weekday": {"all_data": round(wed_busiest.mean(), 3),
                              "without_" + DAY: round(float(np.sum(w * wed_busiest)), 3)},
    "p_mon_quietest_weekday": {"all_data": round(mon_quietest.mean(), 3),
                               "without_" + DAY: round(float(np.sum(w * mon_quietest)), 3)},
}

# 3. Current-level trend factor used by the scenario predictions.
t_last = float(tk.add_features(pd.read_csv(HERE / "data" / "tickets.csv",
                                           parse_dates=["date"]))["time_std"].iloc[-1])
trend_now = np.exp(post["beta_trend"].values.ravel() * t_last)
out["current_level_trend_factor"] = {"time_std_last_day": round(t_last, 4),
                                     "mean": round(float(trend_now.mean()), 3),
                                     "eti89": [round(float(q), 3) for q in
                                               np.quantile(trend_now, [0.055, 0.945])]}

# 4. 300-seed check: is this dataset's quiet Monday a simulator bug or sampling noise?
truth = json.loads((HERE / "data" / "true_params.json").read_text())
rows = []
for s in range(300):
    f = tk.add_features(tk.simulate_tickets(seed=s)[0])
    rows.append(f[(f.release == 0) & (f.post_release == 0)].groupby("day_of_week")["tickets"]
                .mean().reindex(tk.DOW_LABELS))
sims = pd.DataFrame(rows)
f = tk.add_features(pd.read_csv(HERE / "data" / "tickets.csv", parse_dates=["date"]))
this = f[(f.release == 0) & (f.post_release == 0)].groupby("day_of_week")["tickets"].mean()
out["simulator_monday_check"] = {
    "statistic": "mean tickets on Mondays with no release and no day-after-release",
    "seeds": "0-299",
    "this_dataset_seed": truth["data_seed"],
    "this_dataset_value": round(float(this["Mon"]), 2),
    "percentile_across_seeds": round(float((sims["Mon"] < this["Mon"]).mean()), 4),
    "long_run_mean_by_dow": sims.mean().round(2).to_dict(),
    "expected_by_dow_without_incidents": {
        d: round(float(np.exp(truth["intercept"] + e)), 2)
        for d, e in truth["dow_effect"].items()},
}

(RESULTS / "extra_checks.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
