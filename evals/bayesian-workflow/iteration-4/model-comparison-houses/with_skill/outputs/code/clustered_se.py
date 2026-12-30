"""Neighborhood-clustered SE for ELPD differences.

`dse` from azs.compare treats the N pointwise differences as independent. Houses in the
same neighborhood share an effect, so their pointwise differences can be correlated;
summing differences within each neighborhood and using the J cluster totals,
SE = sqrt(J * Var(cluster totals)), is the conservative counterpart.

Usage: python clustered_se.py --results ../house-prices-comparison
"""
import argparse
import json
import os
import warnings

import arviz as az
import arviz_stats as azs
import numpy as np
import pandas as pd
from scipy import stats

from models import BUILDERS, Standardizer
from wrappers import HousePriceWrapper

warnings.filterwarnings("ignore")


def clustered(d, groups):
    tot = pd.Series(d).groupby(groups).sum()
    se_iid = float(np.sqrt(d.size * np.var(d)))  # same convention as azs.compare's dse
    se_cl = float(np.sqrt(tot.size * np.var(tot, ddof=1)))  # conservative, ddof=1
    return {"diff": float(d.sum()), "se_iid": se_iid, "se_clustered": se_cl,
            "z_clustered": float(d.sum() / se_cl),
            # P(hierarchical worse), normal approx with the clustered SE
            "p_hier_worse_clustered": float(stats.norm.cdf(-d.sum() / se_cl)),
            "n_clusters": int(tot.size),
            "share_clusters_hier_better": float(np.mean(tot > 0)),
            "clusters_favoring_pooled": sorted(tot[tot < 0].index.tolist())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    a = ap.parse_args()
    df = pd.read_csv(os.path.join(a.results, "data", "houses.csv"))
    g = df["neighborhood"].to_numpy()
    # obs-level LOO (hierarchical: PSIS + exact reloo for the k>0.7 house, as in the comparison)
    dts = {m: az.from_netcdf(os.path.join(a.results, m, "inference_data.nc")) for m in BUILDERS}
    loo_p = azs.loo(dts["pooled"], pointwise=True)
    loo_h = azs.loo(dts["hierarchical"], pointwise=True)
    wrapper = HousePriceWrapper("hierarchical", df, dts["hierarchical"],
                                seed=sum(map(ord, "house-prices-comparison-analysis-v1")) + 1)
    loo_h = azs.reloo(wrapper, loo_orig=loo_h, pointwise=True)
    d_loo = np.asarray(loo_h.elpd_i.values) - np.asarray(loo_p.elpd_i.values)
    pw = pd.read_csv(os.path.join(a.results, "comparison_logo", "pointwise_elpd.csv"))
    d_logo = (pw["elpd_i_hierarchical"] - pw["elpd_i_pooled"]).to_numpy()
    out = {"psis_loo_hier_minus_pooled": clustered(d_loo, g),
           "logo_kfold_hier_minus_pooled": clustered(d_logo, pw["neighborhood"].to_numpy()),
           "reloo_refit_convergence": wrapper.fit_log}
    with open(os.path.join(a.results, "comparison", "clustered_se.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
