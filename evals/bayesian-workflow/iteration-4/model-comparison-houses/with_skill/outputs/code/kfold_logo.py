"""Leave-neighborhood-out cross-validation (grouped K-fold) for both models.

PSIS-LOO answers "how well do I predict a NEW HOUSE in a neighborhood I already have
sales from?". If the model will also price houses in neighborhoods absent from the
training data, the relevant question is different, and must be answered by holding
out whole neighborhoods. Both models are scored on IDENTICAL folds.

Outputs in <results>/comparison_logo/: compare.csv/png, folds.csv, kfold.json

Usage:
    python kfold_logo.py --data ../house-prices-comparison/data/houses.csv \
        --results ../house-prices-comparison --k 7
"""

import argparse
import json
import os
import warnings

import arviz as az
import arviz_plots as azs_plots
import arviz_stats as azs
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import norm  # noqa: E402

from cv_utils import make_group_folds  # noqa: E402
from models import BUILDERS  # noqa: E402
from wrappers import HousePriceWrapper  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

RANDOM_SEED = sum(map(ord, "house-prices-comparison-logo-v1"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--results", required=True)
    parser.add_argument("--k", type=int, default=7)
    args = parser.parse_args()
    out = os.path.join(args.results, "comparison_logo")
    os.makedirs(out, exist_ok=True)

    df = pd.read_csv(args.data)
    folds = make_group_folds(df["neighborhood"].to_numpy(), k=args.k, seed=RANDOM_SEED)
    # Guard: no neighborhood split across folds (else this is not leave-neighborhood-out)
    assert (df.assign(f=folds).groupby("neighborhood")["f"].nunique() == 1).all()
    pd.DataFrame({"neighborhood": df["neighborhood"], "fold": folds}).to_csv(
        os.path.join(out, "folds.csv"), index=False
    )

    kfolds, fit_logs = {}, {}
    for i, name in enumerate(BUILDERS):
        dt = az.from_netcdf(os.path.join(args.results, name, "inference_data.nc"))
        wrapper = HousePriceWrapper(name, df, dt, seed=RANDOM_SEED + i)
        # Same explicit `folds` for both models: a fair, paired comparison.
        kfolds[name] = azs.loo_kfold(dt, wrapper, folds=folds, pointwise=True)
        fit_logs[name] = wrapper.fit_log
        print(name, "elpd_logo", kfolds[name].elpd, "se", kfolds[name].se)

    cmp = azs.compare(kfolds, method="stacking", round_to="none")
    cmp.to_csv(os.path.join(out, "compare.csv"))
    pc = azs_plots.plot_compare(cmp)
    pc.savefig(os.path.join(out, "compare.png"), bbox_inches="tight")
    plt.close("all")

    # Per-house difference, for the paired view
    d = np.asarray(kfolds["hierarchical"].elpd_i.values) - np.asarray(kfolds["pooled"].elpd_i.values)
    tot = pd.Series(d).groupby(df["neighborhood"].to_numpy()).sum()
    se_cl = np.sqrt(tot.size * np.var(tot, ddof=1))
    pointwise = pd.DataFrame({
        "neighborhood": df["neighborhood"], "fold": folds,
        **{f"elpd_i_{n}": np.asarray(v.elpd_i.values) for n, v in kfolds.items()},
    })
    pointwise.to_csv(os.path.join(out, "pointwise_elpd.csv"), index=False)
    per_fold = pointwise.groupby("fold")[[f"elpd_i_{n}" for n in kfolds]].sum().round(3)
    result = {
        "k": args.k,
        "per_fold_elpd": per_fold.reset_index().to_dict(orient="records"),
        "note_p": "p from loo_kfold = sum(in-sample lpd_i - held-out elpd_i); with whole "
                  "neighborhoods held out it measures the in-sample/new-neighborhood gap, "
                  "not an effective number of parameters.",
        "neighborhoods_per_fold": df.assign(f=folds).groupby("f")["neighborhood"].nunique().tolist(),
        "compare": cmp.reset_index(names="model").to_dict(orient="records"),
        "elpd_logo": {n: {"elpd": float(v.elpd), "se": float(v.se)} for n, v in kfolds.items()},
        "hier_minus_pooled": {
            "elpd_diff": float(d.sum()),
            "se_diff_iid": float(np.sqrt(d.size * np.var(d))),
            # Held-out houses of one neighborhood share an unknown effect -> correlated
            # errors; the iid dse / p_worse from azs.compare are optimistic here.
            "se_diff_clustered": float(se_cl),
            "p_hier_worse_clustered": float(norm.cdf(-d.sum() / se_cl)),
            "share_houses_hier_better": float(np.mean(d > 0)),
        },
        "refit_convergence": fit_logs,
        "all_refits_converged": all(
            f["rhat_max"] <= 1.01 and f["divergences"] == 0 and f["ess_tail_min"] >= 400
            for logs in fit_logs.values() for f in logs
        ),
    }
    with open(os.path.join(out, "kfold.json"), "w") as f:
        json.dump(result, f, indent=2, default=float)
    print(cmp.to_string())
    print(json.dumps({k: result[k] for k in ("hier_minus_pooled", "all_refits_converged", "neighborhoods_per_fold")}, indent=2))


if __name__ == "__main__":
    main()
