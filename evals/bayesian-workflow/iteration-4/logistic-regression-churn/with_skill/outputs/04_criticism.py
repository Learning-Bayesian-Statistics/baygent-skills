"""Model criticism for both specifications + LOO comparison + prior sensitivity.

Per spec (churn-logistic/<spec>/): summary.csv, trace.png, forest.png,
posterior_predictive.png (PAVA calibration curve -- the binary-outcome PPC),
ppc_mean.png, binned_residuals.png, grouped_ppc.json, psense.json/psense.png.
Top level: loo_compare.csv / loo_compare.json.
"""

import json
import warnings

import arviz_plots as azp
import arviz_stats as azs
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymc as pm
import xarray as xr

import churn_lib as cl
from config import FEATURES, RESULTS, rng_for
from model import build_model, design, load_split

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

SPECS = ["linear", "logtenure"]
train, _ = load_split()
idatas = {}
out_json = {}

for spec in SPECS:
    d = RESULTS / spec
    idata = xr.open_datatree(d / "inference_data.nc").load()
    idatas[spec] = idata

    # ---------------------------------------------------------- summary + R-hat
    summ = azs.summary(idata, var_names=["intercept", "beta"])  # 89% ETI by default
    summ.to_csv(d / "summary.csv")
    rhat_max = float(summ["r_hat"].max())
    print(spec, "\n", summ.to_string())

    # --------------------------------------------------------------- plots
    azp.plot_trace(idata, var_names=["intercept", "beta"]).savefig(d / "trace.png")
    azp.plot_rank(idata, var_names=["intercept", "beta"]).savefig(d / "rank.png")
    azp.plot_forest(idata, var_names=["intercept", "beta"], combined=True).savefig(d / "forest.png")
    # Binary outcome: PAVA calibration curve is the informative PPC (plot_ppc_dist is a flat 0/1 line)
    azp.plot_ppc_pava(idata).savefig(d / "posterior_predictive.png")
    azp.plot_ppc_tstat(idata, t_stat="mean").savefig(d / "ppc_mean.png")

    # ------------------- posterior churn probabilities for the training customers
    st = cl.Standardizer.from_dict(json.load(open(RESULTS / f"standardizer_{spec}.json")))
    X, y, ids = design(train, st)
    with build_model(X, y, ids):
        probs = pm.sample_posterior_predictive(
            idata, var_names=["churn_prob"], random_seed=rng_for(f"crit-{spec}"), progressbar=False
        ).posterior_predictive["churn_prob"]
    p_mean = probs.mean(("chain", "draw")).values  # posterior MEAN probability
    y_rep = idata.posterior_predictive["churned"]  # (chain, draw, customer)

    # ---- grouped PPC by predictor bins: does the model reproduce churn rate per bin?
    # (in-sample, so conservative; an extreme p-value is still evidence of misfit)
    rows = []
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.8), sharey=True)
    for ax, f in zip(axes, FEATURES):
        x = train[f]
        bins = x.clip(upper=5) if f == "support_tickets_last_90d" else pd.qcut(x, 10, duplicates="drop", labels=False)
        bins = np.asarray(bins)
        xs, res, se2, lo, hi = [], [], [], [], []
        for b in np.unique(bins):
            m = bins == b
            obs = y[m].mean()
            rep = y_rep.isel(customer=np.where(m)[0]).mean("customer")  # replicated bin rate per draw
            ppp = float((rep >= obs).mean())
            pred = p_mean[m].mean()
            rows.append({"feature": f, "bin": int(b), "n": int(m.sum()), "x_mean": float(x[m].mean()),
                         "observed_rate": float(obs), "predicted_rate": float(pred), "ppp": ppp})
            xs.append(x[m].mean())
            res.append(obs - pred)
            se2.append(2 * np.sqrt(pred * (1 - pred) / m.sum()))
            q = rep.quantile([0.055, 0.945]).values - pred
            lo.append(q[0]); hi.append(q[1])
        xs, res, se2 = map(np.asarray, (xs, res, se2))
        ax.fill_between(xs, -se2, se2, color="0.85", label="±2 SE (binomial)")
        ax.axhline(0, color="0.4", lw=1)
        ax.plot(xs, res, "o-", color="C3", ms=4, label="observed − predicted")
        if f == "tenure_months":
            ax.set_xscale("log")
            ax.set_xticks([1, 3, 6, 12, 24, 48]); ax.set_xticklabels(["1", "3", "6", "12", "24", "48"])
            ax.minorticks_off()
        ax.set_xlabel(f + (" (5 = 5+)" if f == "support_tickets_last_90d" else " (decile mean)"))
    axes[0].set_ylabel("binned residual (churn rate)")
    axes[0].legend(fontsize=8, loc="lower left")
    fig.suptitle(f"Binned residuals by predictor — {spec} model (training data)")
    fig.tight_layout()
    fig.savefig(d / "binned_residuals.png", dpi=110)
    plt.close(fig)

    grouped = pd.DataFrame(rows)
    grouped.to_csv(d / "grouped_ppc.csv", index=False)
    extreme = grouped[(grouped["ppp"] < 0.025) | (grouped["ppp"] > 0.975)]
    out_json[spec] = {
        "rhat_max_from_azs_summary": rhat_max,
        "n_bins": len(grouped),
        "n_bins_extreme_ppp(<0.025 or >0.975)": len(extreme),
        "extreme_bins": extreme[["feature", "bin", "n", "x_mean", "observed_rate", "predicted_rate", "ppp"]]
        .round(4).to_dict(orient="records"),
        "max_abs_binned_residual": float(np.abs(grouped["observed_rate"] - grouped["predicted_rate"]).max()),
    }

    # ------------------------------------------------------ prior sensitivity
    assert "log_likelihood" in idata.children and "log_prior" in idata.children
    ps = azs.psense_summary(idata, var_names=["intercept", "beta"])
    print(ps)
    ps.to_json(d / "psense.json", orient="index")
    azp.plot_psense_dist(idata, var_names=["intercept", "beta"]).savefig(d / "psense.png")

# ------------------------------------------------------------ LOO comparison
cmp = azs.compare({s: idatas[s] for s in SPECS}, round_to="none")
print(cmp)
cmp.to_csv(RESULTS / "loo_compare.csv")
out_json["loo_compare"] = json.loads(cmp.to_json(orient="index", default_handler=str))
azp.plot_compare(cmp).savefig(RESULTS / "loo_compare.png")

with open(RESULTS / "criticism.json", "w") as fh:
    json.dump(out_json, fh, indent=2, default=str)
print(json.dumps(out_json, indent=2, default=str))
