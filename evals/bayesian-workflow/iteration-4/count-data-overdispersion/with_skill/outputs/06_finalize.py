"""Step 5: identifiability check, readable psense figure, and main-model artifacts at slug root."""

import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import arviz as az  # noqa: E402
import arviz_plots as azp  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "support-tickets-negbin"
MAIN = "negbin_ext"
idata = az.from_netcdf(RESULTS / MAIN / "inference_data.nc")
post = idata.posterior

# Identifiability: posterior correlations between the scalar parameters + the release/dow terms.
names = ["intercept", "beta_release", "beta_post_release", "beta_trend", "overdispersion"]
cols = {n: post[n].values.ravel() for n in names}
for d in post["dow_effect"].dow.values:
    cols[f"dow_effect[{d}]"] = post["dow_effect"].sel(dow=d).values.ravel()
labels = list(cols)
corr = np.corrcoef(np.vstack([cols[k] for k in labels]))
np.fill_diagonal(corr, 0)
i, j = np.unravel_index(np.abs(corr).argmax(), corr.shape)
ident = {"max_abs_corr": round(float(abs(corr[i, j])), 3), "pair": [labels[i], labels[j]],
         "corr_beta_release_vs_dow": {
             d: round(float(np.corrcoef(cols["beta_release"], cols[f"dow_effect[{d}]"])[0, 1]), 3)
             for d in post["dow_effect"].dow.values}}
(RESULTS / "identifiability.json").write_text(json.dumps(ident, indent=2))
print(json.dumps(ident, indent=2))

azp.plot_pair(idata, var_names=["intercept", "beta_release", "beta_post_release", "beta_trend"])
plt.gcf().savefig(RESULTS / "pair.png", dpi=100, bbox_inches="tight")
plt.close("all")

# psense figure restricted to the interpretable effects (the full table is in psense.json).
azp.plot_psense_dist(idata, var_names=["beta_release", "beta_post_release", "beta_trend",
                                       "overdispersion"])
plt.gcf().savefig(RESULTS / MAIN / "psense.png", dpi=100, bbox_inches="tight")
plt.close("all")

# Main-model artifacts at the slug root, under the canonical names the report references.
for name in ["inference_data.nc", "model_graph.png", "trace.png", "rank.png", "forest.png",
             "posterior_predictive.png", "ppc_rootogram.png", "pit_ecdf.png", "pit_coverage.png",
             "psense.png", "summary.csv", "diagnostics.json", "calibration.json", "psense.json",
             "check_report.json", "residuals.png", "residuals.csv"]:
    shutil.copy2(RESULTS / MAIN / name, RESULTS / name)
print("copied main-model artifacts to", RESULTS)
