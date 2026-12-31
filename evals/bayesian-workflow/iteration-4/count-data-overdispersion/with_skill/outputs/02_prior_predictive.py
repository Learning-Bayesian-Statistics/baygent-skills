"""Step 1: prior predictive checks for every model, run BEFORE any fitting.

Decision rule (references/priors.md): if >10% of prior-predictive days are clearly
implausible, tighten priors. "Clearly implausible" here = more than 200 tickets in one day for
a company whose usual day has 5-15 tickets (20x the typical volume).
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import arviz_plots as azp  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pymc as pm  # noqa: E402

import tickets as tk  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "support-tickets-negbin"
RANDOM_SEED = sum(map(ord, "support-tickets-prior-predictive"))
rng = np.random.default_rng(RANDOM_SEED)

df = tk.add_features(pd.read_csv(HERE / "data" / "tickets.csv", parse_dates=["date"]))
y = df["tickets"].to_numpy()

report = {"seed": RANDOM_SEED, "implausible_threshold": 200, "observed": {
    "mean": float(y.mean()), "max": int(y.max()), "var_to_mean": float(y.var() / y.mean())}}

for kind in tk.MODEL_KINDS:
    model = tk.build_model(df, kind)
    with model:
        prior = pm.sample_prior_predictive(draws=1000, random_seed=rng)
    sims = prior.prior_predictive["tickets"]  # (chain, draw, day)
    per_dataset_mean = sims.mean("day")
    per_dataset_max = sims.max("day")
    vm = sims.var("day") / sims.mean("day")
    report[kind] = {
        "share_days_gt_200": round(float((sims > 200).mean()), 4),
        "share_days_ge_40": round(float((sims >= 40).mean()), 4),
        "share_zero_days": round(float((sims == 0).mean()), 4),
        "daily_count_quantiles_5_50_95_99": [
            float(q) for q in np.quantile(sims.values, [0.05, 0.5, 0.95, 0.99])
        ],
        "dataset_mean_quantiles_5_50_95": [
            round(float(q), 2) for q in np.quantile(per_dataset_mean.values, [0.05, 0.5, 0.95])
        ],
        "dataset_max_median": float(per_dataset_max.median()),
        "var_to_mean_quantiles_5_50_95": [
            round(float(q), 2) for q in np.nanquantile(vm.values, [0.05, 0.5, 0.95])
        ],
        "share_datasets_mean_within_observed_x0.5_x2": round(float(
            ((per_dataset_mean > y.mean() / 2) & (per_dataset_mean < 2 * y.mean())).mean()), 3),
    }

    if kind in ("negbin", "negbin_ext"):
        azp.plot_ppc_dist(
            prior, group="prior_predictive", kind="ecdf", num_samples=100,
            visuals={"observed_dist": {"color": "black"}},  # off by default for priors
        )
        fig = plt.gcf()
        for ax in fig.axes:
            ax.set_xlim(0, 150)
        fig.suptitle(f"Prior predictive ECDF ({kind}) vs observed (black); x cut at 150", y=1.04)
        name = "prior_predictive.png" if kind == "negbin_ext" else f"prior_predictive_{kind}.png"
        fig.savefig(RESULTS / name, dpi=110, bbox_inches="tight")
        plt.close("all")

(RESULTS / "prior_predictive.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
