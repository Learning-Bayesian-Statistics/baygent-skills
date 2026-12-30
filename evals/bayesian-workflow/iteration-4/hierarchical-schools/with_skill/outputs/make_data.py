"""Generate the SYNTHETIC school test-score dataset (no real data was provided).

Writes data/school_scores.csv (one row per student) and data/true_params.json
(the generating values, used only afterwards for a parameter-recovery check —
never by the model).
"""

import json
import os

from school_utils import school_summaries, simulate_scores

DATA_SEED = sum(map(ord, "school-scores-synthetic-v1"))  # fixed, documented seed

os.makedirs("data", exist_ok=True)
df, truth = simulate_scores(seed=DATA_SEED)
df.to_csv("data/school_scores.csv", index=False)
with open("data/true_params.json", "w") as f:
    json.dump(truth, f, indent=2)

print(f"seed={DATA_SEED}; {len(df)} students in {df['school'].nunique()} schools")
print(school_summaries(df).round(1).to_string())
print(f"overall mean={df['score'].mean():.1f}, sd={df['score'].std():.1f}, "
      f"min={df['score'].min():.1f}, max={df['score'].max():.1f}")
