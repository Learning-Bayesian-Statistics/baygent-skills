"""Generate the SYNTHETIC factory-injury dataset (no real data were provided).

Writes data/injuries.csv and data/truth.json.

The simulated typical-factory rate ratio is 0.85 (a 15% reduction) -- deliberately
NOT the 0.75 the informative prior is centred on, so the sensitivity analysis has
something to detect: if truth == prior, prior-induced bias would be invisible.
"""

import json
import os

import numpy as np

from helpers import simulate_injuries

RANDOM_SEED = sum(map(ord, "safety-program-synthetic-data"))

if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    df, truth = simulate_injuries(np.random.default_rng(RANDOM_SEED))
    truth["random_seed"] = RANDOM_SEED
    df.to_csv("data/injuries.csv", index=False)
    with open("data/truth.json", "w") as f:
        json.dump(truth, f, indent=2)

    pre, post = df[df.post == 0], df[df.post == 1]
    crude_pre = pre.injuries.sum() / pre.employees.sum() * 12 * 100
    crude_post = post.injuries.sum() / post.employees.sum() * 12 * 100
    print(df.head())
    print(f"rows={len(df)}  factories={df.factory.nunique()}  months={df.month_index.nunique()}")
    print(f"employees per factory: {df.groupby('factory').employees.mean().describe().round(0).to_dict()}")
    print(f"total injuries pre={pre.injuries.sum()}  post={post.injuries.sum()}")
    print(f"crude rate per 100 FTE-yr: pre={crude_pre:.2f} post={crude_post:.2f} ratio={crude_post / crude_pre:.3f}")
    print(f"monthly count: mean={df.injuries.mean():.2f} var={df.injuries.var():.2f} max={df.injuries.max()} zeros={(df.injuries == 0).mean():.2%}")
    print(json.dumps(truth, indent=2))
