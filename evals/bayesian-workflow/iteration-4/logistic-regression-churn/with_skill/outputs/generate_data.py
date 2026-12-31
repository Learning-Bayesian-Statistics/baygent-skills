"""Generate the SYNTHETIC churn dataset (no real data was provided).

Writes data/churn.csv (what the analysis sees) and data/ground_truth.json (the true
data-generating coefficients; read only by 06_recovery.py at the very end).
"""

import json
from pathlib import Path

import churn_lib as cl

HERE = Path(__file__).resolve().parent
DATA_SEED = sum(map(ord, "churn-synthetic-data-v1"))

out = HERE / "data"
out.mkdir(exist_ok=True)
df, p_true = cl.simulate_churn(n=5000, seed=DATA_SEED)
df.to_csv(out / "churn.csv", index=False)
with open(out / "ground_truth.json", "w") as f:
    json.dump({"seed": DATA_SEED, "truth": cl.TRUTH, "mean_true_prob": float(p_true.mean())}, f, indent=2)

print(df.describe().round(2).to_string())
print("churn rate:", round(df["churned"].mean(), 4), "| mean true p:", round(p_true.mean(), 4))
