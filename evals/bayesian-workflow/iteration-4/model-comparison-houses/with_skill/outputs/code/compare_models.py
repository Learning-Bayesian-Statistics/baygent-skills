"""Compare two (or more) fitted models on out-of-sample predictive performance.

Reusable on your own InferenceData files: each needs `observed_data`,
`posterior_predictive` and `log_likelihood` groups (with nutpie, run
`pm.compute_log_likelihood(idata, model=model)` after sampling), fitted to the SAME
observations on the SAME outcome scale.

What it produces in --out:
  compare.csv / compare.png    azs.compare (PSIS-LOO ELPD, elpd_diff ± dse, p_worse,
                               diagnostics, stacking weights) + azp.plot_compare
  khat_<model>.png             Pareto-k per observation (LOO reliability)
  pointwise_elpd_diff.png      where the better model wins / loses, per observation
                               (by group size if --groups-csv is given)
  comparison.json              everything above + LOO RMSE/MAE/CRPS/median APE

Usage:
    python compare_models.py --idata pooled=path/a.nc --idata hierarchical=path/b.nc \
        --out results/comparison [--groups-csv data.csv --group-col neighborhood]
"""

from __future__ import annotations

import argparse
import json
import os
import warnings

import arviz as az
import arviz_plots as azp
import arviz_stats as azs
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from cv_utils import assert_comparable  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)


def _json_safe(o):
    """Replace NaN/inf with None so comparison.json is strict JSON."""
    if isinstance(o, dict):
        return {k: _json_safe(v) for k, v in o.items()}
    if isinstance(o, list | tuple):
        return [_json_safe(v) for v in o]
    if isinstance(o, float | np.floating):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    return o


def loo_summary(loo, k_before_correction=None) -> dict:
    """LOO summary. NOTE: azs.reloo sets k = 0 for refitted points, so for a corrected
    object pass the original Pareto-k values to keep the pre-correction diagnosis."""
    k = np.asarray(loo.pareto_k.values, dtype=float)
    k0 = k if k_before_correction is None else np.asarray(k_before_correction, dtype=float)
    return {
        "max_k_before_correction": float(np.nanmax(k0)),
        "n_k_above_good_k_before_correction": int(np.sum(k0 > loo.good_k)),
        "elpd": float(loo.elpd),
        "se": float(loo.se),
        "p_loo": float(loo.p),
        "n": int(loo.n_data_points),
        "good_k": float(loo.good_k),
        "max_k": float(np.nanmax(k)),
        "n_k_above_good_k": int(np.sum(k > loo.good_k)),
        "idx_k_above_good_k": np.where(k > loo.good_k)[0].tolist(),
    }


def predictive_metrics(dt) -> dict:
    """LOO-based point-prediction metrics on the outcome scale + LOO CRPS (proper).

    These use the full-data PSIS weights: points re-estimated by an exact refit
    (azs.reloo) for the ELPD are NOT corrected here (no refit draws to weight).
    """
    rmse = azs.loo_metrics(dt, kind="rmse")
    mae = azs.loo_metrics(dt, kind="mae")
    crps = azs.loo_score(dt, kind="crps", pointwise=True)
    # LOO predictive median on log-price -> price; median absolute % error in dollars
    med, _ = azs.loo_expectations(dt, kind="median")
    y = np.asarray(dt["observed_data"][list(dt["observed_data"].data_vars)[0]].values)
    ape = np.abs(np.exp(np.asarray(med.values)) - np.exp(y)) / np.exp(y)
    return {
        "loo_rmse_log": float(rmse.mean), "loo_rmse_log_se": float(rmse.se),
        "loo_mae_log": float(mae.mean), "loo_mae_log_se": float(mae.se),
        "loo_crps": float(crps.mean), "loo_crps_se": float(crps.se),
        "loo_median_ape_pct": float(100 * np.median(ape)),
        "_crps_pointwise": np.asarray(crps.pointwise.values, dtype=float),
    }


def run_comparison(idatas: dict, out: str, loos: dict | None = None, groups=None,
                   k_before_correction: dict | None = None) -> dict:
    os.makedirs(out, exist_ok=True)
    assert_comparable(idatas)  # same observations, same outcome scale, log_lik present
    names = list(idatas)
    loos = loos or {n: azs.loo(idatas[n], pointwise=True) for n in names}

    # --- 1. ELPD comparison + stacking weights ---
    cmp = azs.compare(loos, method="stacking", round_to="none")
    cmp.to_csv(os.path.join(out, "compare.csv"))
    pc = azp.plot_compare(cmp)
    pc.savefig(os.path.join(out, "compare.png"), bbox_inches="tight")
    plt.close("all")

    # --- 2. LOO reliability per model ---
    per_model = {}
    for n in names:
        per_model[n] = loo_summary(loos[n], (k_before_correction or {}).get(n))
        pc = azp.plot_khat(loos[n])
        pc.savefig(os.path.join(out, f"khat_{n}.png"))
        plt.close("all")

    # --- 3. Predictive metrics (same LOO machinery, more interpretable units) ---
    metrics = {n: predictive_metrics(idatas[n]) for n in names}
    best, worst = cmp.index[0], cmp.index[-1]
    d_crps = metrics[best].pop("_crps_pointwise") - metrics[worst].pop("_crps_pointwise")
    for n in names:
        metrics[n].pop("_crps_pointwise", None)
    crps_diff = {
        "best_minus_worst_mean": float(d_crps.mean()),
        "se": float(d_crps.std(ddof=1) / np.sqrt(d_crps.size)),
        "note": "CRPS here is negated (higher = better); positive = best model better. "
                "SE treats observations as independent (grouped data: see clustered SE).",
    }

    # --- 4. Pointwise ELPD differences: who gains, where ---
    diff_i = np.asarray(loos[best].elpd_i.values) - np.asarray(loos[worst].elpd_i.values)
    pointwise = {
        "share_obs_best_better": float(np.mean(diff_i > 0)),
        "elpd_diff_per_obs": float(diff_i.mean()),
    }
    fig, ax = plt.subplots(figsize=(7, 4))
    if groups is not None:
        groups = np.asarray(groups)
        sizes = pd.Series(groups).map(pd.Series(groups).value_counts()).to_numpy()
        jitter = np.random.default_rng(0).uniform(-0.15, 0.15, size=sizes.size)
        ax.scatter(sizes * np.exp(jitter), diff_i, s=10, alpha=0.5)
        ax.set_xscale("log")
        ax.set_xlabel("houses in the neighborhood (log scale, jittered)")
        by_size = pd.DataFrame({"size": sizes, "diff": diff_i})
        by_size["bucket"] = pd.cut(by_size["size"], [0, 3, 10, 30, np.inf], labels=["1-3", "4-10", "11-30", "31+"])
        agg = by_size.groupby("bucket", observed=True)["diff"].agg(["count", "mean", "sum"])
        pointwise["by_group_size"] = agg.round(3).reset_index().to_dict(orient="records")
    else:
        ax.scatter(np.arange(diff_i.size), diff_i, s=10, alpha=0.5)
        ax.set_xlabel("observation")
    ax.axhline(0, color="k", lw=1)
    ax.set_ylabel(f"ELPD_i({best}) − ELPD_i({worst})")
    ax.set_title(f"Pointwise LOO ELPD difference (>0: {best} predicts that house better)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "pointwise_elpd_diff.png"), dpi=120)
    plt.close(fig)

    result = {
        "compare": cmp.reset_index(names="model").to_dict(orient="records"),
        "loo": per_model,
        "predictive_metrics": metrics,
        "crps_difference": crps_diff,
        "pointwise": pointwise,
    }
    with open(os.path.join(out, "comparison.json"), "w") as f:
        json.dump(_json_safe(result), f, indent=2, allow_nan=False)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--idata", action="append", required=True, help="name=path.nc (repeat)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--groups-csv", default=None)
    parser.add_argument("--group-col", default=None)
    args = parser.parse_args()
    idatas = {}
    for spec in args.idata:
        name, path = spec.split("=", 1)
        idatas[name] = az.from_netcdf(path)
    groups = None
    if args.groups_csv:
        groups = pd.read_csv(args.groups_csv)[args.group_col].to_numpy()
    res = run_comparison(idatas, args.out, groups=groups)
    print(pd.DataFrame(res["compare"]).to_string())
    print(json.dumps(res["loo"], indent=2))


if __name__ == "__main__":
    main()
