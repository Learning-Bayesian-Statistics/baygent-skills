"""Data checks (all rows) + seeded 80/20 train/test split + EDA figure (training rows only).

Raw-data exploration (not a posterior quantity), so plain matplotlib is fine here.
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import DATA, FEATURES, RESULTS, SPLIT_SEED, TARGET, TEST_FRACTION

df = pd.read_csv(DATA / "churn.csv")

# ---------------------------------------------------------------- data checks
checks = {
    "n_rows": len(df),
    "n_missing": int(df[FEATURES + [TARGET]].isna().sum().sum()),
    "n_duplicate_ids": int(df["customer_id"].duplicated().sum()),
    "churn_rate": float(df[TARGET].mean()),
    "tenure_min": int(df["tenure_months"].min()),
    "tenure_at_cap_72": int((df["tenure_months"] == 72).sum()),
    "share_zero_tickets": float((df["support_tickets_last_90d"] == 0).mean()),
    "spend_skew": float(df["monthly_spend"].skew()),
    "corr": df[FEATURES].corr(method="spearman").round(3).to_dict(),
}
print(json.dumps(checks, indent=2))

# ---------------------------------------------------------- train/test split
rng = np.random.default_rng(SPLIT_SEED)
is_test = np.zeros(len(df), dtype=bool)
is_test[rng.choice(len(df), int(round(TEST_FRACTION * len(df))), replace=False)] = True
split = pd.DataFrame({"customer_id": df["customer_id"], "set": np.where(is_test, "test", "train")})
split.to_csv(DATA / "split.csv", index=False)
print(split["set"].value_counts().to_dict(), "| train churn rate:", round(df.loc[~is_test, TARGET].mean(), 4),
      "| test churn rate:", round(df.loc[is_test, TARGET].mean(), 4))


# ------------------------------------------- churn rate by binned predictor
# TRAINING rows only: the held-out customers must not inform the choice of specification.
df_all, df = df, df.loc[~is_test].reset_index(drop=True)
fig, axes = plt.subplots(1, 4, figsize=(16, 3.8), sharey=True)
for ax, f in zip(axes, FEATURES):
    x = df[f]
    if f == "support_tickets_last_90d":
        bins = x.clip(upper=5)  # 5 = "5+"
    else:
        bins = pd.qcut(x, 10, duplicates="drop")
    g = df.groupby(bins, observed=True).agg(x=(f, "mean"), rate=(TARGET, "mean"), n=(TARGET, "size"))
    se = np.sqrt(g["rate"] * (1 - g["rate"]) / g["n"])
    ax.errorbar(g["x"], g["rate"], yerr=2 * se, fmt="o-", color="C0", ms=4, capsize=2)
    ax.axhline(df[TARGET].mean(), color="0.6", ls="--", lw=1)
    ax.set_xlabel(f + (" (5 = 5+)" if f == "support_tickets_last_90d" else " (decile means)"))
    if f == "tenure_months":
        ax.set_xscale("log")
        ax.set_xticks([1, 3, 6, 12, 24, 48])
        ax.set_xticklabels(["1", "3", "6", "12", "24", "48"])
        ax.minorticks_off()
        ax.set_xlabel("tenure_months (decile means, log axis)")
axes[0].set_ylabel("observed churn rate (±2 SE)")
fig.suptitle(f"Empirical churn rate by predictor (training customers only, n={len(df):,})")
fig.tight_layout()
fig.savefig(RESULTS / "eda_churn_by_predictor.png", dpi=110)

with open(RESULTS / "eda.json", "w") as fh:
    json.dump(checks, fh, indent=2)
