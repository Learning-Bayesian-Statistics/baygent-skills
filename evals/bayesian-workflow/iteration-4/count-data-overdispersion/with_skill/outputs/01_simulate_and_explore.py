"""Step 0: simulate the (synthetic) dataset and explore it.

No data file was provided, so this generates a realistic 180-day dataset matching the
description. The ground truth goes to data/true_params.json and is only used after fitting.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import tickets as tk  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RESULTS = HERE / "support-tickets-negbin"
DATA.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)

DATA_SEED = sum(map(ord, "support-tickets-synthetic-data"))

df, truth = tk.simulate_tickets(n_days=180, end_date="2026-10-23", seed=DATA_SEED)
df.to_csv(DATA / "tickets.csv", index=False)
truth["data_seed"] = DATA_SEED
(DATA / "true_params.json").write_text(json.dumps(truth, indent=2))

y = df["tickets"]
eda = {
    "n_days": len(df),
    "date_range": [str(df["date"].min().date()), str(df["date"].max().date())],
    "mean": round(float(y.mean()), 2),
    "variance": round(float(y.var()), 2),
    "variance_to_mean": round(float(y.var() / y.mean()), 2),
    "share_days_5_to_15": round(float(((y >= 5) & (y <= 15)).mean()), 3),
    "n_days_ge_40": int((y >= 40).sum()),
    "max": int(y.max()),
    "n_release_days": int(df["release"].sum()),
    "by_release": df.groupby("release")["tickets"].agg(["count", "mean", "var", "max"])
    .round(2).to_dict(orient="index"),
    "by_dow_non_release": df[df["release"] == 0].groupby("day_of_week")["tickets"]
    .agg(["count", "mean", "var"]).reindex(tk.DOW_LABELS).round(2).to_dict(orient="index"),
    "days_ge_40": df.loc[y >= 40, ["date", "day_of_week", "release", "tickets"]]
    .assign(date=lambda d: d["date"].dt.strftime("%Y-%m-%d")).to_dict(orient="records"),
}
(RESULTS / "eda.json").write_text(json.dumps(eda, indent=2, default=str))
print(json.dumps(eda, indent=2, default=str))

# Raw-data view (not a model output, so plain matplotlib is the right tool here).
fig, ax = plt.subplots(figsize=(11, 3.6))
ax.plot(df["date"], y, color="0.35", lw=1, label="tickets per day")
rel = df["release"] == 1
ax.scatter(df.loc[rel, "date"], y[rel], color="C3", zorder=3, s=28, label="release day")
ax.axhline(40, color="C1", ls="--", lw=1, label="40 tickets")
ax.set_ylabel("tickets")
ax.set_title("Daily support tickets (synthetic data, 180 days)")
ax.legend(loc="upper left", frameon=False, ncol=3)
fig.tight_layout()
fig.savefig(RESULTS / "eda_timeseries.png", dpi=130)
print("saved", RESULTS / "eda_timeseries.png")
