"""Step 4 - Robustness: does the conclusion depend on our choices?

(a) "Community of priors": refit with a SKEPTICAL and a VAGUE prior on the drug effect.
    Same likelihood, so LOO can't (and shouldn't) rank them; we compare the conclusions.
(b) Alternative data models, compared with PSIS-LOO on the same outcome (follow-up SBP):
      - change-score model (baseline slope fixed at 1, i.e. analyse post - pre)
      - ANCOVA with a separate residual SD per arm
Writes:
    bp-drug-ancova/forest.png, prior_community.json, model_comparison.csv/.json, compare.png
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import arviz as az
import arviz_plots as azp
import arviz_stats as azs
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymc as pm

import bp_lib

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "bp-drug-ancova")
PARAMS = ["treatment_effect", "intercept", "baseline_slope", "sigma"]

df = bp_lib.load_trial()
with open(os.path.join(RESULTS, "priors.json")) as f:
    pj = json.load(f)
BASE = {k: tuple(pj[k]["params"]) for k in PARAMS}


def fit(name, priors, **model_kwargs):
    seed = sum(map(ord, f"bp-drug-{name}-v1"))  # fixed, documented, per-model seed
    rng = np.random.default_rng(seed)
    model = bp_lib.build_ancova(df, priors, **model_kwargs)
    with model:
        idata = pm.sample(
            nuts_sampler="nutpie",
            nuts_sampler_kwargs={"low_rank_modified_mass_matrix": True},
            chains=4, draws=2000, tune=1000, random_seed=rng,
        )
        pm.compute_log_likelihood(idata, model=model)
    idata.to_netcdf(os.path.join(RESULTS, f"inference_data_{name}.nc"))
    has_errors = azs.diagnose(idata, show_diagnostics=False)
    return idata, bool(has_errors), seed


def tau_summary(idata, baseline_slope_fixed=None):
    t = idata.posterior["treatment_effect"]
    pre_c = idata.constant_data["sbp_pre_centered"].to_numpy()
    kw = dict(baseline_slope_fixed=baseline_slope_fixed)
    diff = (bp_lib.expected_share_below(idata.posterior, pre_c, 1, **kw)
            - bp_lib.expected_share_below(idata.posterior, pre_c, 0, **kw))
    return {
        "share_below_140_difference_mean": float(diff.mean()),
        "nnt_from_mean_difference": float(1 / diff.mean()),
        "mean": float(t.mean()),
        "sd": float(t.std()),
        "eti_89": bp_lib.eti(t, 0.89),
        "eti_95": bp_lib.eti(t, 0.95),
        "P(effect<0)": bp_lib.prob_below(t, 0),
        "P(effect<-5)": bp_lib.prob_below(t, -5),
    }


primary = az.from_netcdf(os.path.join(RESULTS, "inference_data.nc"))
fits = {"elicited (primary)": (primary, False, sum(map(ord, "bp-drug-ancova-v1")))}

alt = pj["alternatives"]
fits["skeptical"] = fit(
    "skeptical", {**BASE, "treatment_effect": tuple(alt["skeptical"]["treatment_effect"])}
)
fits["vague reference"] = fit(
    "vague", {**BASE, "treatment_effect": tuple(alt["vague_reference"]["treatment_effect"])}
)
fits["change-score"] = fit("changescore", BASE, baseline_slope_fixed=1.0)
fits["ANCOVA, SD by arm"] = fit("sigmabyarm", BASE, sigma_by_arm=True)

# ---- community of priors -------------------------------------------------------------
community = {}
prior_spec = {
    "elicited (primary)": BASE["treatment_effect"],
    "skeptical": tuple(alt["skeptical"]["treatment_effect"]),
    "vague reference": tuple(alt["vague_reference"]["treatment_effect"]),
}
for name in prior_spec:
    idata, err, seed = fits[name]
    community[name] = {
        "prior_on_treatment_effect": f"Normal({prior_spec[name][0]}, {prior_spec[name][1]})",
        "convergence_problems": err,
        "seed": seed,
        **tau_summary(idata),
    }
with open(os.path.join(RESULTS, "prior_community.json"), "w") as f:
    json.dump(community, f, indent=2)
print(json.dumps(community, indent=2))

# ---- forest plot of the drug effect across priors and data models ----------------------
pc = azp.plot_forest(
    {k: v[0] for k, v in fits.items()},
    var_names=["treatment_effect"],
    combined=True,
    ci_kind="eti",
    ci_probs=[0.5, 0.89],
    figure_kwargs={"figsize": (10, 4)},
)
pc.add_legend("model", loc="upper left", bbox_to_anchor=(0.0, 1.0))
pc.savefig(os.path.join(RESULTS, "forest.png"))
plt.close("all")

# ---- LOO comparison of the data models (same outcome, same priors) ---------------------
cmp_models = {k: fits[k][0] for k in ["elicited (primary)", "change-score", "ANCOVA, SD by arm"]}
cmp = azs.compare(cmp_models, round_to=2)
print(cmp)
cmp.to_csv(os.path.join(RESULTS, "model_comparison.csv"))
pc = azp.plot_compare(cmp)
pc.savefig(os.path.join(RESULTS, "compare.png"))
plt.close("all")

data_models = {}
for name in ["change-score", "ANCOVA, SD by arm"]:
    idata, err, seed = fits[name]
    fixed = 1.0 if name == "change-score" else None
    data_models[name] = {"convergence_problems": err, "seed": seed,
                         **tau_summary(idata, baseline_slope_fixed=fixed)}
sig = fits["ANCOVA, SD by arm"][0].posterior["sigma"]
data_models["ANCOVA, SD by arm"]["sigma_placebo_mean"] = float(sig.sel(arm="placebo").mean())
data_models["ANCOVA, SD by arm"]["sigma_drug_mean"] = float(sig.sel(arm="drug").mean())
ratio = sig.sel(arm="drug") / sig.sel(arm="placebo")
data_models["ANCOVA, SD by arm"]["sd_ratio_drug_over_placebo_eti_89"] = bp_lib.eti(ratio, 0.89)
data_models["ANCOVA, SD by arm"]["P(sd_drug<sd_placebo)"] = bp_lib.prob_below(ratio, 1.0)
out = {
    "loo_compare": json.loads(cmp.to_json(orient="index")),
    "data_models": data_models,
}
with open(os.path.join(RESULTS, "model_comparison.json"), "w") as f:
    json.dump(out, f, indent=2, default=str)
print(json.dumps(data_models, indent=2))
