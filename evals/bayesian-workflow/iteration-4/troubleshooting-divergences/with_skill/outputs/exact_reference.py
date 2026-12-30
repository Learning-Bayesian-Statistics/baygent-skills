"""MCMC-free ground truth for the demo (SYNTHETIC data).

With known sigma_j, theta_j ~ N(mu, tau) and mu ~ N(0, 10), integrating out
theta and mu analytically gives
    y | tau ~ MVN(0, diag(sigma^2 + tau^2) + 10^2 * 1 1^T)
so p(tau | y) ∝ HalfCauchy(tau; 5) * MVN(y; 0, Sigma(tau)) -- a 1-D density we
can integrate on a grid. This checks the long non-centered reference run
independently of any sampler.

Also: where do the divergences of the "sample longer" centered runs sit?
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pymc as pm
from scipy import stats

from demo_model import RANDOM_SEED, centered_model, sigma, y
from triage import divergence_location, divergence_tail_share, per_chain_table

warnings.filterwarnings("ignore")
RES = Path(__file__).parent / "results"

# --- exact marginal posterior of tau (grid in log tau for resolution near 0)
log_tau = np.linspace(np.log(1e-6), np.log(500), 200_001)
tau = np.exp(log_tau)
J = len(y)
logpost = np.empty_like(tau)
for i, t in enumerate(tau):
    cov = np.diag(sigma**2 + t**2) + 100.0 * np.ones((J, J))
    logpost[i] = stats.multivariate_normal.logpdf(y, mean=np.zeros(J), cov=cov) + stats.halfcauchy.logpdf(t, scale=5)
# density over log tau needs the Jacobian (tau)
w = np.exp(logpost - logpost.max()) * tau
w /= np.trapezoid(w, log_tau)
cdf = np.concatenate([[0.0], np.cumsum(0.5 * (w[1:] + w[:-1]) * np.diff(log_tau))])
p_tau_lt_1 = float(np.interp(0.0, log_tau, cdf))
q05 = float(np.exp(np.interp(0.05, cdf, log_tau)))
print(f"Exact P(tau < 1 | y) = {p_tau_lt_1:.4f}; exact 5% quantile of tau = {q05:.4f}")
ref = json.load(open(RES / "demo_meta.json"))["reference"]
print(f"MCMC reference (NC, 4x10000): P(tau<1) = {ref['p_tau_lt_1']:.4f}, q05 = {ref['tau_q05']:.4f}")

# --- where do divergences sit when the centered model is just run longer?
model = centered_model()
locs = []
for s in [RANDOM_SEED, RANDOM_SEED + 1, RANDOM_SEED + 2]:
    with model:
        idata = pm.sample(nuts_sampler="nutpie", nuts_sampler_kwargs={"low_rank_modified_mass_matrix": True},
                          chains=4, draws=4000, tune=3000, random_seed=s, progressbar=False)
    loc = divergence_location(idata, ["tau", "mu"])
    share = divergence_tail_share(idata, ["tau", "mu"])["tau"]
    n_div = int(idata["sample_stats"]["diverging"].sum())
    pr = per_chain_table(idata, ["tau"])["pct_repeated"].round(1).tolist()
    print(f"seed {s}: {n_div} divergences; mean pooled percentile tau={loc['tau']:.3f}, mu={loc['mu']:.3f}; "
          f"% repeated draws per chain {pr}; tau bottom-10% share {share['low']:.2f} (p={share['p_low']:.2g})")
    locs.append({"seed": s, "n_div": n_div, **loc, "tau_tail_share": share, "pct_repeated_per_chain": pr})

json.dump({"exact_p_tau_lt_1": p_tau_lt_1, "exact_tau_q05": q05, "longer_run_divergence_location": locs},
          open(RES / "exact_reference.json", "w"), indent=2)
