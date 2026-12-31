---
name: bayesian-workflow
description: >
  Opinionated Bayesian modeling workflow with PyMC and ArviZ. Contains critical guardrails
  (nutpie sampler, prior/posterior predictive checks, LOO-PIT calibration, prior sensitivity
  checks, intervals with stated probability and kind, non-centered parameterizations,
  reproducible seeds) that agents won't
  apply unprompted — always consult before writing Bayesian model code. Trigger on: building
  probabilistic/Bayesian models, prior elicitation, MCMC inference, convergence diagnostics
  (divergences, R-hat, ESS), model comparison (LOO-CV, ELPD, stacking weights),
  hierarchical/multilevel models, count regressions, logistic regression with uncertainty,
  prior sensitivity analysis, reporting Bayesian results, or mentions of PyMC, ArviZ,
  InferenceData, credible intervals, posterior distributions, shrinkage, uncertainty
  quantification. Also trigger for model comparison, diagnosing sampling problems, choosing
  priors, or presenting stats to non-technical audiences.
license: MIT
metadata:
  author: "[Alexandre Andorra](https://alexandorra.github.io/)"
  version: "1.6"
---

# Bayesian Workflow

## Workflow overview

Every Bayesian analysis follows this sequence. Do not skip steps -- especially model criticism.

1. **Formulate** — Define the generative story. What underlying process, that we're precisely trying to model, created the data?
2. **Specify priors** — See [references/priors.md](references/priors.md)
3. **Implement in PyMC** — Write the model. Prefer PyMC 5+ syntax. Use the latest version possible.
4. **Run prior predictive checks** — `pm.sample_prior_predictive()`. Verify priors produce plausible data ranges before fitting
5. **Inference** — `pm.sample(nuts_sampler="nutpie", nuts_sampler_kwargs={"adaptation": "low_rank"})`. Prefer nutpie with its low-rank mass-matrix adaptation (see **Sampling** below); use PyMC's own NUTS for discrete variables, a custom `init` or callbacks. Run at least 2 chains (4 suggested).
6. **Diagnose convergence** — Run `scripts/diagnose_model.py` (or `arviz_stats.diagnose(idata)` interactively). The script also checks what `diagnose` misses: tail ESS against 100 × chains and nutpie/numpyro tree-depth saturation. See [references/diagnostics.md](references/diagnostics.md)
7. **Criticize the model** — See [references/model-criticism.md](references/model-criticism.md)
8. **Check prior sensitivity** — Run `psense_summary(idata)` to verify conclusions are robust to prior choices. In hierarchical models pass `prior_var_names=` with the top-level priors (`var_names` only filters the report). Visualize with `plot_psense_dist(idata)` from `arviz_plots`. Requires `log_likelihood` and `log_prior` in the InferenceData — compute them after sampling if needed. See [references/sensitivity.md](references/sensitivity.md)
9. **Compare models** (if applicable) — See [references/model-comparison.md](references/model-comparison.md)
10. **Report results** — For deliverable analyses (or when asked), generate `<slug>/report.md` using the canonical template in [references/reporting.md](references/reporting.md). Run `scripts/check_diagnostics.py` to turn raw diagnostics into qualitative ratings + an ordered next-steps list, and use that output to fill the Assessment lines and Suggested Next Steps section. When the user mentions a non-technical audience or is new to Bayesian stats, additionally adapt the prose to plain language and include a glossary — but keep the canonical report structure as the audit trail.

## Installation

Install from conda-forge or with uv/pip — both work for PyMC, nutpie and ArviZ:

```bash
mamba install -c conda-forge pymc nutpie arviz arviz-stats arviz-plots preliz netcdf4 h5netcdf
```

Keep `netcdf4` and `h5netcdf`: without them, saving a fit fails after sampling.

On PyMC 5, use `pip install nutpie==0.16.9` (not on conda-forge): earlier releases lack `adaptation="low_rank"`, and later ones can't save InferenceData with ArviZ 0.23.

See **Stack compatibility** below for the PyMC 5.x vs 6.x / ArviZ 0.23 vs 1.x notes.

## Stack compatibility (PyMC 5.x and 6.x)

This skill teaches the **latest** PyMC 6 / ArviZ 1.x idioms and stays runnable on
PyMC 5.x during the transition (regulated/corporate environments can't always
upgrade freely). The scripts are verified on **both** stacks.

Most code is identical across versions. Where an API genuinely diverges, prefer the
form that runs on **both**:

| Task | Modern (PyMC 6 / ArviZ 1.x) | Legacy (PyMC 5 / ArviZ 0.23) |
|---|---|---|
| Posterior-predictive plot | `arviz_plots.plot_ppc_dist(idata)` — runs on both | `az.plot_ppc(idata)` (removed in ArviZ 1.x) |
| Trace / rank plot | `az.plot_trace(idata, var_names=[...])`; rank view `az.plot_rank(idata, var_names=[...])` — both run on both, but **pass `var_names`**: ArviZ 1.x errors when the auto-selected set exceeds its subplot cap (e.g. a vector `Deterministic` like `mu` with an `obs` dim) | `az.plot_trace(idata, kind="rank_vlines")` (the `kind=` arg is 0.23-only) |
| Prior-predictive draws | `pm.sample_prior_predictive(draws=500)` — runs on both | `samples=500` (removed in PyMC 6) |
| Summary table | `azs.summary(idata)` (arviz-stats) — runs on both; 89% ETI by default | `az.summary` (its defaults and interval keywords differ between ArviZ 0.23 and 1.x) |
| Sampler output type | `DataTree` | `InferenceData` |
| Low-rank mass matrix (nutpie) | `nuts={"adaptation": "low_rank"}` (the `nuts_sampler_kwargs` form still works but warns) | `nuts_sampler_kwargs={"adaptation": "low_rank"}` — also works on PyMC 6; `nuts={...}` is silently ignored on PyMC 5 |

`arviz_plots` (`azp`) and `arviz_stats` (`azs`) install on **both** stacks with the same API,
so lead with `azp.*` plots and `azs.*` statistics (`azs.summary`, `azs.loo`, `azs.compare`,
`azs.diagnose`). The `az.*` umbrella differs between ArviZ 0.23 and 1.x (names, keywords and
interval defaults), so avoid it in code meant to run on both. `idata.to_netcdf()` works on
both; `InferenceData` and `DataTree` are both xarray-backed, so `.sel()` and friends are
identical.

## PyMC model template

```python
import pymc as pm
import arviz as az
import numpy as np

RANDOM_SEED = sum(map(ord, "churn-logistic-v1"))  # any fixed, documented seed
rng = np.random.default_rng(RANDOM_SEED)

# always use dimensions and coordinates in PyMC models
with pm.Model(coords={"obs": df.index}) as model:
    # Data containers let you swap in new predictors later (see pm.set_data below)
    x = pm.Data("x", df["x"].to_numpy(), dims="obs")

    # --- Priors ---
    # Always document WHY each prior was chosen
    intercept = pm.Normal("intercept", mu=0, sigma=10)  # weakly informative
    slope = pm.Normal("slope", mu=0, sigma=2.5)  # on the standardized predictor
    sigma = pm.HalfNormal("sigma", sigma=1)

    # --- Data model --- (a variable can't share its name with a dimension)
    pm.Normal(
        "y", mu=intercept + slope * x, sigma=sigma,
        observed=df["y"].to_numpy(), shape=x.shape, dims="obs",
    )

    # --- Prior predictive check --- (keep it separate; inspect before fitting)
    prior_pred = pm.sample_prior_predictive(random_seed=rng)

    # --- Inference --- nutpie with low-rank mass-matrix adaptation; >= 2 chains
    idata = pm.sample(
        nuts_sampler="nutpie",
        nuts_sampler_kwargs={"adaptation": "low_rank"},
        chains=4,
        random_seed=rng,
    )

    # --- Posterior predictive check ---
    pm.sample_posterior_predictive(idata, extend_inferencedata=True, random_seed=rng)

    # --- Log-likelihood (LOO, LOO-PIT) and log-prior (prior sensitivity) ---
    pm.compute_log_likelihood(idata, model=model)
    pm.stats.compute_log_prior(idata, model=model)

# --- Save immediately after sampling ---
# Late crashes can destroy valid results. Save to disk before any post-processing.
idata.to_netcdf("model_output.nc")
```

## Sampling

Sample with **nutpie and its low-rank-plus-diagonal mass-matrix adaptation**:
`nuts_sampler_kwargs={"adaptation": "low_rank"}` turns it on under PyMC 5 and 6, so the
template uses it (nutpie deprecates the older `low_rank_modified_mass_matrix` alias). PyMC 6
warns that `nuts_sampler_kwargs` is deprecated; code that only targets PyMC 6 can write
`nuts={"adaptation": "low_rank"}` instead, which PyMC 5 silently ignores (check for the
`num_eigenvalues` sample stat if unsure it is on). Static posterior correlations
are common and the low-rank correction usually costs only seconds
([LBS episode with Adrian Seyboldt](https://learnbayesstats.com/episode/faster-sampling-mass-matrix-adaptation-hmc-nutpie-seyboldt-carlson)).

- It does not fix funnels or other geometry that changes across the posterior: reparameterize.
- On an ill-conditioned problem the adaptation can be unstable; if warmup misbehaves, compare
  with the diagonal default (drop the kwarg).
- It is nutpie-only. PyMC's own NUTS (for discrete variables, a custom `init` or callbacks)
  uses its own adaptation.

## Critical rules

- **Always run prior predictive checks** before sampling. If prior predictions span implausible ranges, fix priors first. If you have issues or doubts for some parameters, use the [PreliZ](https://preliz.readthedocs.io/en/latest/) package to elicit priors from the user.
- **Always check convergence** before interpreting results. R-hat > 1.01 or ESS < 100 * nbr_chains means the results are unreliable.
- **Always run posterior predictive checks**. A model that fits well numerically but cannot reproduce the data is useless.
- **Always run calibration checks with [scripts/calibration_check.py](scripts/calibration_check.py)** (PIT / coverage). It uses LOO-PIT whenever a pointwise log-likelihood exists (`pm.compute_log_likelihood(idata, model=model)`, which LOO-CV needs anyway), ArviZ's `pot_c` uniformity test, and ArviZ's PIT-ECDF plots of the tested values. In-sample PPC-PIT is only the fallback: it uses the data twice, so it flags correct hierarchical models as under-confident. See [references/model-criticism.md](references/model-criticism.md).
- **Document every prior choice** with a brief justification in a code comment.
- **Never report point estimates alone**. Always include credible intervals. ArviZ's default (89% ETI in `azs.summary`) is fine; state the probability and kind of every interval, and change them only for a domain reason — no interval width is magic (see [references/reporting.md](references/reporting.md)).
- **Run `scripts/diagnose_model.py` as the first diagnostic on every model.** It checks R-hat, bulk and tail ESS, divergences, tree-depth saturation (PyMC, nutpie and numpyro stat names) and E-BFMI. `arviz_stats.diagnose(idata)` is a quick alternative, but it checks bulk ESS only and skips nutpie's tree-depth stat. Follow up with `azp.plot_trace(idata, var_names=[...])` or `azp.plot_rank(idata, var_names=[...])`; pass `var_names`, since a vector `Deterministic` over `obs` exceeds the subplot cap.
- **Run at least 2 chains (4 suggested).** R-hat needs several chains. Pass `chains=` explicitly when results must reproduce across machines: the default depends on the CPU count.
- **Use a fixed, documented seed.** Any value works; a descriptive one helps (`RANDOM_SEED = sum(map(ord, "my-analysis-name"))`). Thread one `rng = np.random.default_rng(RANDOM_SEED)` through `pm.sample(random_seed=rng)`, `pm.sample_prior_predictive(random_seed=rng)` and numpy.
- **Save InferenceData immediately after sampling** with `idata.to_netcdf("model_output.nc")`. Late crashes or kernel restarts can destroy valid MCMC results — save before any post-processing.
- **Use ArviZ for all plots and calibration.** Don't write custom plotting code when ArviZ already handles it — including for binary data, count data, and calibration. ArviZ developers have thought through edge cases so you don't have to.
- **Prefer xarray over numpy for InferenceData operations.** `InferenceData` and `DataTree` objects are backed by xarray — use xarray's labeled indexing (`.sel()`, `.mean(dim=...)`, etc.) instead of converting to numpy arrays. This preserves dimension labels, avoids shape bugs, and makes code more readable. Fall back to numpy only when xarray can't do what you need.
- **Generate `<slug>/report.md` for deliverable analyses, or when asked** (quick questions don't need it). Store all artifacts (`inference_data.nc`, `trace.png`, `forest.png`, `posterior_predictive.png`, `pit_ecdf.png`, `summary.csv`, `diagnostics.json`, `calibration.json`) in a slug-named results folder, and produce `report.md` from the canonical template in [references/reporting.md](references/reporting.md). Code without an interpreted, fixed-shape report is incomplete.
- **Use `scripts/check_diagnostics.py` to interpret diagnostics.** Pipe the JSON outputs of `diagnose_model.py` (and optionally `calibration_check.py` and `psense_summary`) into `check_diagnostics.py` to get per-section qualitative ratings and an ordered, actionable Suggested Next Steps list. Report its ratings and numbers as they are; if a cross-check (`azs.summary`, plots) disagrees, say so and state why you override.
- **Always use the posterior mean (not median) for predictive probabilities.** The proper Bayesian predictive distribution averages over the posterior: `P(Y=k|x) = (1/S) Σ P(Y=k|x,θₛ)`. This is the mean, not the median. The median does not correspond to the posterior predictive distribution, can violate probability coherence (probabilities may not sum to 1), and biases calibration due to Jensen's inequality. In code: use `np.mean(probs, axis=sample_axis)`, never `np.median(...)`.
- **Use `pm.set_data()` + `pm.sample_posterior_predictive()` for out-of-sample predictions.** Don't manually extract posterior samples and recompute predictions — let PyMC propagate uncertainty properly. Define predictors as `pm.Data(...)` during model building, then swap in new data:

```python
# After fitting the template model:
with model:
    pm.set_data({"x": x_new}, coords={"obs": np.arange(len(x_new))})
    oos_preds = pm.sample_posterior_predictive(idata, predictions=True, random_seed=rng)
```

- **Check model identifiability before interpreting components.** If two model components always appear together in the likelihood (e.g., a league intercept and a home advantage term when every observation is from home perspective), their individual posteriors reflect prior assumptions, not data signal — only their sum is identified. Use `az.plot_pair()` to check for strong posterior correlations between components. If correlation is near ±1, the components are not separately identifiable — either merge them or restructure the data.

## Common model families

| Problem | Data model | Typical priors | Reference |
|---|---|---|---|
| Continuous outcome | Normal / StudentT | Normal, Gamma avoiding 0 for positive-constrained parameters | [references/priors.md](references/priors.md) |
| Binary outcome | Bernoulli or Binomial if aggregated, with logit inverse-link | Normal(0, 1.5) on coeffs | [references/priors.md](references/priors.md) |
| Count data | Poisson / NegBinomial | Gamma on rate, avoiding 0 | [references/priors.md](references/priors.md) |
| Count data with excess zeros | ZeroInflatedPoisson / ZeroInflatedNegBinomial | Gamma on rate; Beta or Normal+logit on zero-inflation prob | [references/priors.md](references/priors.md) |
| Positive count data (no zeros) | Hurdle Poisson / Hurdle NegBinomial | Separate zero-gate (Bernoulli) and count (Truncated) components | [references/priors.md](references/priors.md) |
| Ordinal outcome | OrderedLogistic (cumulative link) | Normal on coeffs; Normal with ordered transform on cutpoints | [references/priors.md](references/priors.md) |
| Censored data (survival, limits of detection) | `pm.Censored(dist, lower, upper)` | Same as uncensored, applied to underlying distribution | [references/priors.md](references/priors.md) |
| Truncated data | `pm.Truncated(dist, lower, upper)` | Same as underlying distribution | [references/priors.md](references/priors.md) |
| High-dimensional / sparse regression | Normal / StudentT with sparsity prior on coefficients | Regularized Horseshoe or R2-D2 on coeffs | [references/priors.md](references/priors.md) |
| Hierarchical / multilevel | Varies | See partial pooling pattern | [references/hierarchical.md](references/hierarchical.md) |
| Time series | state space models / Gaussian Processes | Problem-specific | [references/priors.md](references/priors.md) |

## Utility scripts

Run these in order — each script's output feeds the next.

```bash
# 1. Run convergence + LOO + PPC checks (writes diagnostics.json)
python scripts/diagnose_model.py --idata <slug>/inference_data.nc --output <slug>/diagnostics.json

# 2. Run calibration check (writes calibration.json + pit_ecdf.png + pit_coverage.png)
python scripts/calibration_check.py --idata <slug>/inference_data.nc --output <slug>/calibration.json --save-plots --plot-dir <slug>/

# 3. Interpret the JSON outputs into qualitative ratings + suggested next steps
python scripts/check_diagnostics.py --diagnostics <slug>/diagnostics.json --calibration <slug>/calibration.json --output <slug>/check_report.json
```

Step 3 is what powers the `report.md` Assessment lines and Suggested Next Steps section. Start from the harness output rather than hand-rolling interpretations from raw R-hat / ESS / Pareto-k numbers; if a cross-check disagrees, state the override and why.

See [scripts/](scripts/) for all available utilities.

## Common gotchas

These are battle-tested lessons that save hours of debugging:

- **With nutpie, don't rely on `idata_kwargs` for `log_likelihood` or `log_prior`**: PyMC 5 ignores both, and PyMC 6 still honours `log_likelihood` (deprecated) but ignores `log_prior`. Compute them after sampling: `pm.compute_log_likelihood(idata, model=model)` (LOO-CV, LOO-PIT) and `pm.stats.compute_log_prior(idata, model=model)` (prior sensitivity).
- **`azp.plot_khat()` takes the LOO object**, not InferenceData: pass `azs.loo(idata, pointwise=True)`.
- **Group-level scale priors with mass piled at zero** (`HalfCauchy`, whose mode is 0, or the improper `HalfFlat`) let the sampler wander into the funnel's neck near zero in hierarchical models; `HalfCauchy`'s heavy tail also allows implausibly large scales. Use `Gamma(2, ...)`, which has zero density at zero and avoids that region; `Exponential` favours small values but does not avoid zero (its mode is at 0), so use it only when that is what you mean. If there's no group-level variation to detect, you don't need the hierarchy.
- **Python conditionals in models** (`if x > 0`) don't work inside PyMC. Use `pm.math.switch` or `pytensor.tensor.where` instead.
- **Unstandardized predictors** make shared priors inappropriate and slow sampling. Usually standardize before fitting (always when predictors sit on very different scales or share a prior), then back-transform for interpretation.
- **Horseshoe priors create a double-funnel geometry** that standard NUTS can struggle with. Always use the **regularized (Finnish) horseshoe** (Piironen & Vehtari, 2017), which adds a slab component that smooths the geometry. Set `target_accept=0.95` or higher. If you see divergences with a horseshoe model, this is almost certainly the cause.
- **`np.median` on posterior predictive probabilities is a silent bug.** It does not produce the Bayesian predictive distribution and can yield probabilities that don't sum to 1 across categories. Always use `np.mean` over the posterior samples dimension.
- **Discrete latents: marginalize, don't plug in.** Gradient-based methods (NUTS in nutpie or PyMC, and variational methods such as Pathfinder) cannot handle discrete variables; PyMC's default `pm.sample()` falls back to a compound Metropolis step for them, which mixes poorly. Prefer to **marginalize** the discrete latents — `pmx.marginalize(model, [...])` or analytic integration — and feed a **true mixture likelihood** downstream (exact, O(K) per observation, NUTS-compatible). Plugging a soft relaxation (soft-min/argmax, or `E[z]`) into a nonlinear function is mathematically wrong: it is not the marginal and can return out-of-bounds values. Any mixture also needs an identification constraint (e.g. `ordered` components) or chains will label-switch.
- **Overlapping data subsets in a likelihood double-count.** When a likelihood is assembled from per-subset terms, the subsets must partition the data *disjointly* — an observation that lands in two terms is counted twice, silently over-shrinking the posterior. Partition disjointly, or model the overlap explicitly.

## When things go wrong

| Symptom | Likely cause | Fix |
|---|---|---|
| Divergences | Posterior geometry issue | Reparameterize (non-centered), increase `target_accept` to 0.95-0.99 |
| Low ESS | High autocorrelation | More tuning steps, reparameterize, reduce correlations |
| R-hat > 1.01 | Chains haven't mixed | More draws, better initialization, check for multimodality |
| Prior pred. looks wrong | Bad priors | Tighten or shift priors, use domain knowledge |
| Post. pred. misses data | Model misspecification | Add complexity (varying slopes, different data model, interaction terms) |
| `log_likelihood` missing | nutpie doesn't auto-store it | Call `pm.compute_log_likelihood(idata, model=model)` after sampling |
| Slow model | Large Deterministics or recompilation | Profile with `model.profile(model.logp())`, avoid large `Deterministic` arrays |
| Slow to initialize / poor warmup | Bad starting point | Try `pm.sample(nuts_sampler="pymc", init="jitter+adapt_diag_grad")` (nutpie ignores `init`), or run `pmx.fit(method="pathfinder")` first (`import pymc_extras as pmx`) and pass its estimates as `initvals` (with `nuts_sampler="pymc"` on PyMC 5, where nutpie ignores `initvals`) |
| Prior sensitivity flag | Prior-data conflict or strong prior | Check `psense_summary(idata)` — see [references/sensitivity.md](references/sensitivity.md). Justify or revise the flagged prior |
