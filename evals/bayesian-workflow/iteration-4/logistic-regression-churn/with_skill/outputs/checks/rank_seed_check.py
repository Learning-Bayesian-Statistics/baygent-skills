"""Robustness check: refit the final model with 2 other seeds (and 1000 draws/chain) to see
whether the lowish rank-ECDF p-values of the main run (spend 0.04, tickets 0.03) persist.
If they move around between seeds, they were chance; if they stay low, mixing is suspect."""
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")
import arviz_plots as azp, arviz_stats as azs, numpy as np, pymc as pm
import churn_lib as cl
from config import FEATURES
from model import build_model, design, load_split

train, _ = load_split()
# Fit the standardizer in memory (do NOT overwrite churn-logistic/standardizer_logtenure.json)
st = cl.Standardizer.fit(train, FEATURES, log_features=["tenure_months"])
X, y, ids = design(train, st)
for seed in [101, 202]:
    with build_model(X, y, ids):
        idata = pm.sample(nuts_sampler="nutpie", nuts_sampler_kwargs={"low_rank_modified_mass_matrix": True},
                          chains=4, draws=1000, tune=1000, var_names=["intercept", "beta"],
                          random_seed=np.random.default_rng(seed), progressbar=False)
    s = azs.summary(idata)
    print(seed, s[["mean", "sd", "ess_bulk", "ess_tail", "r_hat"]].round(3).to_string())
    azp.plot_rank(idata, var_names=["intercept", "beta"]).savefig(Path(__file__).parent / f"rank_seed{seed}.png")
