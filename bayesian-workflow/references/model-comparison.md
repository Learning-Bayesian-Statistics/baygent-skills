# Model Comparison

## Contents
- When to compare models
- LOO-CV comparison
- Stacking weights
- WAIC (and when to prefer LOO)
- Reporting comparisons

## When to compare models

Compare models when you have genuinely different modeling assumptions — not for variable selection. Bayesian model comparison answers: "Which model predicts unseen data better?" LOO-CV works across different data models — they do not need to share the same observation distribution (see [CV-FAQ](https://users.aalto.fi/~ave/CV-FAQ.html#differentmodels)).

For variable selection, use a [BART model](https://github.com/pymc-devs/pymc-bart), or the [kulprit package](https://github.com/bambinos/kulprit).

Common comparison scenarios:
- Linear vs. nonlinear trend
- Different hierarchical structures (varying intercepts vs. varying slopes)
- Different covariate sets guided by domain knowledge

## LOO-CV comparison

The primary comparison tool. Uses PSIS-LOO via `arviz_stats` (the same code on PyMC 5 and 6).

```python
import arviz_plots as azp
import arviz_stats as azs

# Fit multiple models, store InferenceData for each
models = {"m1": idata_1, "m2": idata_2, "m3": idata_3}

# Every model needs its pointwise log-likelihood. Compute it after sampling
# (with nutpie, PyMC 5 ignores idata_kwargs and PyMC 6 deprecates it):
with m1:
    pm.compute_log_likelihood(idata_1)
with m2:
    pm.compute_log_likelihood(idata_2)
with m3:
    pm.compute_log_likelihood(idata_3)

# Compare (stacking weights by default)
comparison = azs.compare(models)
print(comparison)

# Visualize
azp.plot_compare(comparison)
```

**Reading the comparison table**:
- `elpd`: Higher is better (less negative = better predictive accuracy); `se` is its standard error
- `elpd_diff`: Difference from the best model; `dse` is the standard error of that difference
- `p_worse`: Probability that the model is worse than the best one (a normal approximation of `elpd_diff / dse`)
- `diag_diff`, `diag_elpd`: Warnings about when that approximation or the ELPD itself is unreliable (e.g. `N < 100`, high Pareto-k). Read them before trusting `p_worse`
- `weight`: Stacking weight (see below)

**Interpreting differences**:
- Report `elpd_diff` together with `dse` (its standard error): the difference is only as trustworthy
  as it is large relative to that error. A difference much smaller than its `dse` is not evidence
  either way.
- Do **not** reduce the decision to a fixed threshold on `elpd_diff / dse`. ELPD is one input among
  several: read it alongside the posterior predictive checks, calibration/coverage, and what the
  models imply for the quantity you actually care about. Cross-validation summarises predictive fit
  under an M-closed reading and does not, on its own, tell you a model is *true*.
- When two models are close on ELPD, prefer the one that is simpler, better calibrated, or more
  defensible on domain grounds — and say which criterion decided it.

**Grouped (hierarchical) data**:
- Leave-one-*observation*-out answers "how well do we predict a new observation in a group we have
  seen?". If the model will predict *new groups*, cross-validate by group instead
  (`azs.loo_kfold` with folds that hold out whole groups); the ranking can differ.
- `dse` treats observations as independent. That fits the seen-groups question above; a clustered
  SE would overstate the uncertainty there. For *new groups*, the uncertainty that matters is
  between groups: take the SE of the grouped-CV difference across groups (sum the pointwise
  `elpd_diff` within each group, then compute the SE over groups).
- A group with a single observation usually gets a high Pareto-k: leaving it out means predicting a
  new group. Use exact refits (`azs.reloo`) or grouped K-fold rather than a robust likelihood.

## Stacking weights

When no single model is clearly best, use Bayesian stacking to combine predictions:

```python
comparison = azs.compare(models, method="stacking")  # the default
# The "weight" column gives optimal combination weights
```

Stacking weights minimize expected log predictive density loss. They often outperform selecting a single best model.
Report stacking weights alongside ELPD differences — they give a more nuanced picture.

## WAIC (and why LOO instead)

WAIC (Widely Applicable Information Criterion) is asymptotically equivalent to LOO but less robust in practice. ArviZ 1.x no longer provides it (`az.waic` exists only in ArviZ 0.23), so use LOO. **Prefer LOO over WAIC** because:
- LOO provides the Pareto k diagnostic (you know when to trust it)
- WAIC can silently give unreliable results with no warning
- LOO is better calibrated for small samples

Use WAIC only when LOO is computationally infeasible (very rare with PSIS-LOO).

## Reporting comparisons

When reporting model comparisons, always include:

1. Table of ELPD values with standard errors
2. ELPD differences with their standard errors
3. Stacking weights
4. Note any high Pareto k warnings, what they mean, and what to do about it
5. The substantive interpretation — what does the better model imply about the phenomenon? Be careful to NOT make causal claims based on model comparison -- it only tells us about predictive accuracy.

Template:

```markdown
## Model comparison

| Model | ELPD (LOO) | SE | ΔELPD | ΔSE | Weight |
|-------|------------|-----|-------|------|--------|
| Model 1 | -234.5 | 12.3 | 0.0 | — | 0.72 |
| Model 2 | -241.2 | 11.8 | -6.7 | 3.1 | 0.28 |

Model 1 is slightly preferred by LOO (ΔELPD = 6.7, ~2.2× the SE of the difference),
suggesting moderate evidence. Consider domain knowledge to choose one model, 
or use stacking weights to combine predictions.
No observations had Pareto k > 0.7.
```
