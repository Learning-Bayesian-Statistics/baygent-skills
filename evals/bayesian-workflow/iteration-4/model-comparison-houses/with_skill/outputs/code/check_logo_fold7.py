"""Robustness check: refit the one leave-neighborhood-out fold whose hierarchical refit
had a divergence (fold 7, 1/4000 draws) with target_accept=0.95 and a new seed, and
compare its held-out ELPD with the original fold result.

Usage: python check_logo_fold7.py --results ../house-prices-comparison --fold 7
"""
import argparse
import json
import os
import warnings

import arviz as az
import numpy as np
import pandas as pd
from scipy.special import logsumexp

from wrappers import HousePriceWrapper

warnings.filterwarnings("ignore")


def fold_elpd(wrapper, test_idx):
    train, test = wrapper.sel_observations(test_idx)
    idata_k = wrapper.get_inference_data(wrapper.sample(train))
    ll = wrapper.log_likelihood__i(test, idata_k)
    S = ll.sizes["chain"] * ll.sizes["draw"]
    elpd_i = logsumexp(ll.values.reshape(S, -1), axis=0) - np.log(S)
    return float(elpd_i.sum()), wrapper.fit_log[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--fold", type=int, default=7)
    a = ap.parse_args()
    df = pd.read_csv(os.path.join(a.results, "data", "houses.csv"))
    folds = pd.read_csv(os.path.join(a.results, "comparison_logo", "folds.csv"))["fold"].to_numpy()
    test_idx = np.where(folds == a.fold)[0]
    dt = az.from_netcdf(os.path.join(a.results, "hierarchical", "inference_data.nc"))
    out = {}
    for label, ta, seed in [("default_new_seed", None, 11), ("target_accept_0.95", 0.95, 12)]:
        w = HousePriceWrapper("hierarchical", df, dt, seed=seed, target_accept=ta)
        out[label] = dict(zip(("fold_elpd", "fit"), fold_elpd(w, test_idx)))
    out["n_test"] = int(test_idx.size)
    with open(os.path.join(a.results, "comparison_logo", f"fold{a.fold}_robustness.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
