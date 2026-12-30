"""Step 1 - Generate a realistic SYNTHETIC dataset (no real data was provided) and describe it.

To use the real trial instead: `export BP_TRIAL_CSV=/path/to/trial.csv` (columns patient_id,
group, treated, sbp_pre, sbp_post); this step then only validates and describes that file.

Writes:
    data/bp_trial_synthetic.csv   one row per patient (160 rows)
    data/true_params.json         the values used to generate it (for the recovery check only)
    bp-drug-ancova/data_overview.png
    bp-drug-ancova/data_description.json
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import bp_lib

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
RESULTS = os.path.join(HERE, "bp-drug-ancova")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(RESULTS, exist_ok=True)

DATA_SEED = sum(map(ord, "bp-drug-trial-synthetic-data"))  # fixed, documented seed

if bp_lib.is_synthetic():
    df, truth = bp_lib.simulate_trial(seed=DATA_SEED, n_per_arm=80)
    df.to_csv(bp_lib.SYNTHETIC_CSV, index=False)
    with open(os.path.join(DATA_DIR, "true_params.json"), "w") as f:
        json.dump(truth, f, indent=2)
# real or synthetic: load through the validating loader
df = bp_lib.load_trial()

# ---- descriptive statistics (what a reader sees before any modelling) -------------------
df["change"] = df["sbp_post"] - df["sbp_pre"]
desc = {}
for g, sub in df.groupby("group"):
    desc[g] = {
        "n": int(len(sub)),
        "sbp_pre_mean": round(float(sub["sbp_pre"].mean()), 1),
        "sbp_pre_sd": round(float(sub["sbp_pre"].std()), 1),
        "sbp_post_mean": round(float(sub["sbp_post"].mean()), 1),
        "sbp_post_sd": round(float(sub["sbp_post"].std()), 1),
        "change_mean": round(float(sub["change"].mean()), 1),
        "change_sd": round(float(sub["change"].std()), 1),
        "share_post_below_140": round(float((sub["sbp_post"] < 140).mean()), 3),
    }
desc["raw_difference_in_mean_change"] = round(
    desc["drug"]["change_mean"] - desc["placebo"]["change_mean"], 1
)
desc["pre_post_correlation"] = round(float(df[["sbp_pre", "sbp_post"]].corr().iloc[0, 1]), 2)
desc["missing_values"] = int(df.isna().sum().sum())
with open(os.path.join(RESULTS, "data_description.json"), "w") as f:
    json.dump(desc, f, indent=2)
print(json.dumps(desc, indent=2))

# ---- data overview figure (raw data: plain matplotlib, nothing Bayesian yet) ------------
colors = {"placebo": "#7f7f7f", "drug": "#1f77b4"}
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
ax = axes[0]
for g in ["placebo", "drug"]:
    sub = df[df["group"] == g]
    ax.scatter(sub["sbp_pre"], sub["sbp_post"], s=18, alpha=0.7, color=colors[g], label=g)
lims = [df[["sbp_pre", "sbp_post"]].min().min() - 3, df[["sbp_pre", "sbp_post"]].max().max() + 3]
ax.plot(lims, lims, ls="--", color="k", lw=0.8, label="no change")
ax.set_xlabel("Systolic BP before treatment (mmHg)")
ax.set_ylabel("Systolic BP after treatment (mmHg)")
ax.set_title("Each dot is one patient")
ax.legend(frameon=False)

ax = axes[1]
rng = np.random.default_rng(DATA_SEED)
for i, g in enumerate(["placebo", "drug"]):
    sub = df[df["group"] == g]["change"]
    ax.scatter(i + rng.uniform(-0.12, 0.12, len(sub)), sub, s=14, alpha=0.6, color=colors[g])
    ax.hlines(sub.mean(), i - 0.25, i + 0.25, color="k", lw=2)
ax.axhline(0, ls="--", color="k", lw=0.8)
ax.set_xticks([0, 1], ["placebo", "drug"])
ax.set_ylabel("Change in systolic BP, after - before (mmHg)")
ax.set_title("Change per patient (black bar = group average)")
fig.suptitle(f"{'Synthetic' if bp_lib.is_synthetic() else 'Trial'} data: "
             f"{desc['drug']['n']} drug + {desc['placebo']['n']} placebo patients", fontweight="bold")
fig.tight_layout()
fig.savefig(os.path.join(RESULTS, "data_overview.png"), dpi=150)
print("saved data + overview figure")
