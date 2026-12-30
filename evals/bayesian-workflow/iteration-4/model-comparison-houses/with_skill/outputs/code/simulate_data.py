"""Simulate a realistic house-price dataset (the user's own data were not attached).

Generative story (the "truth" both models will be judged against):
- 35 neighborhoods of very unequal size (1 to ~60 sales each), as in real MLS extracts.
- Each neighborhood has a location premium u_j ~ Normal(0, 0.20) on log-price
  (roughly ±20% price for the same house), and pricier neighborhoods also have
  somewhat bigger houses (corr(u_j, neighborhood size shift) ≈ 0.5).
- Square footage ~ LogNormal around 1,800 sq ft; bedrooms follow sqft (1–6).
- log(price) = log(400k) + 0.30 per +1,000 sq ft + 0.02 per bedroom + u_j + eps,
  eps ~ Normal(0, 0.15).

Usage:
    python simulate_data.py --out ../house-prices-comparison/data
"""

import argparse
import json
import os

import numpy as np
import pandas as pd

RANDOM_SEED = sum(map(ord, "house-prices-comparison-data-v1"))

TRUTH = {
    "intercept_log_price_at_1800sqft_3bed": float(np.log(400_000)),
    "beta_per_1000_sqft": 0.30,
    "beta_per_bedroom": 0.02,
    "sigma_neighborhood": 0.20,
    "sigma_residual": 0.15,
    "n_neighborhoods": 35,
}


def simulate(seed: int = RANDOM_SEED) -> tuple[pd.DataFrame, dict]:
    rng = np.random.default_rng(seed)
    J = TRUTH["n_neighborhoods"]

    # Unequal neighborhood sizes: a few big, many small, some with 1-3 sales.
    sizes = np.clip(np.round(rng.lognormal(mean=2.4, sigma=0.9, size=J)), 1, 60).astype(int)

    u = rng.normal(0.0, TRUTH["sigma_neighborhood"], size=J)  # location premium
    # Pricier neighborhoods have bigger houses: correlated log-sqft shift.
    shift = 0.5 * (u / TRUTH["sigma_neighborhood"]) * 0.12 + np.sqrt(1 - 0.25) * rng.normal(0, 0.12, J)

    rows = []
    for j in range(J):
        n = sizes[j]
        sqft = np.round(np.exp(np.log(1800) + shift[j] + rng.normal(0, 0.28, n)), -1)
        sqft = np.clip(sqft, 450, 6000)
        bedrooms = np.clip(np.round(sqft / 650 + rng.normal(0, 0.7, n)), 1, 6).astype(int)
        log_price = (
            TRUTH["intercept_log_price_at_1800sqft_3bed"]
            + TRUTH["beta_per_1000_sqft"] * (sqft - 1800) / 1000
            + TRUTH["beta_per_bedroom"] * (bedrooms - 3)
            + u[j]
            + rng.normal(0, TRUTH["sigma_residual"], n)
        )
        for s, b, lp in zip(sqft, bedrooms, log_price):
            rows.append(
                {
                    "neighborhood": f"N{j + 1:02d}",
                    "sqft": int(s),
                    "bedrooms": int(b),
                    "price": float(np.round(np.exp(lp), -2)),
                }
            )

    df = pd.DataFrame(rows)
    truth = dict(TRUTH)
    truth["neighborhood_effects"] = {f"N{j + 1:02d}": float(u[j]) for j in range(J)}
    truth["neighborhood_sizes"] = {f"N{j + 1:02d}": int(sizes[j]) for j in range(J)}
    truth["seed"] = seed
    return df, truth


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    df, truth = simulate()
    df.to_csv(os.path.join(args.out, "houses.csv"), index=False)
    with open(os.path.join(args.out, "truth.json"), "w") as f:
        json.dump(truth, f, indent=2)
    print(df.describe(include="all").to_string())
    print("\nhouses per neighborhood:", sorted(truth["neighborhood_sizes"].values()))
    print("N =", len(df))


if __name__ == "__main__":
    main()
