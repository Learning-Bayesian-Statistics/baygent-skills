<!-- Saved by the eval orchestrator from the agent's final message: this harness blocks subagents from writing report files. -->
# House Prices: Pooled vs. Neighborhood-Hierarchical Regression — Bayesian Analysis Report

> **Data note.** The user's InferenceData objects were not attached, so this report uses a
> **simulated** dataset (510 sales, 35 neighborhoods, known ground truth) and refits both models
> to demonstrate the comparison end to end. The numbers describe this synthetic market; the
> *procedure* (and `code/compare_models.py`) is what transfers to your own two `.nc` files.

## Executive Summary

For a new sale in a neighborhood with a handful or more of past sales, the hierarchical model
predicts much better than the pooled one. Its out-of-sample predictive accuracy (PSIS-LOO ELPD)
is higher by 264, with an SE of 17.6 assuming independent houses and 54.8 when houses are
clustered by neighborhood (still ≈ 4.8 SE). The typical leave-one-out price error drops from
17.6% to 10.4%, and Bayesian stacking puts 0.99 of the weight on it. The gain comes from
neighborhoods with ≥ 4 sales; neighborhoods with 1–3 sales see no gain. For a house in a
neighborhood absent from the data (leave-neighborhood-out CV) there is no detectable
difference: ΔELPD = +5.8, clustered SE 18.9, approximate 95% interval [−31, +43]. Caveat: the
pooled model *passes* the standard marginal posterior predictive check and LOO-PIT
calibration, so only the comparison and a neighborhood-level predictive check reveal what it
misses. **Recommendation: prefer the hierarchical model.** It contains the pooled model as the
special case σ_nbhd → 0. Re-run this comparison on your real data before relying on it: these
data were simulated from a structure close to the hierarchical model.

## Data and Question

| | |
|---|---|
| Source | Simulated with `code/simulate_data.py` (seed `sum(map(ord, "house-prices-comparison-data-v1"))`); truth in `data/truth.json` |
| Sample size | 510 sales in 35 neighborhoods (1 to 60 sales each; 10 sales sit in neighborhoods with ≤ 3 sales) |
| Key variables | `price` (USD, outcome, modelled as log-price), `sqft` (living area, mean 1,987, SD 610), `bedrooms` (1–6, mean 3.1, SD 1.15), `neighborhood` (35 labels) |
| Question | Which of two fitted models (sqft + bedrooms vs. the same plus a neighborhood hierarchical effect) should be used to predict house prices, and how confident can we be in that choice? |

Prices are right-skewed (median $464k, max $2.34M), so both models use log(price). Predictors
are standardized with the full-sample mean and SD of X only (never price), and the same
standardization is reused in every CV refit. In the simulated truth, pricier neighborhoods
also have larger houses (ρ ≈ 0.5). Neighborhood sizes are very unbalanced.

## Model Specification

![Model graph (pooled)](pooled/model_graph.png)
![Model graph (hierarchical)](hierarchical/model_graph.png)

The model graph shows the directed structure of the generative process. Plates indicate replicated structure (e.g., over observations or groups). Shaded nodes are observed; unshaded nodes are latent parameters or hyperparameters with priors.

**Generative story.**
- **Pooled model (A):** every house's log-price is drawn around one market-wide line in size and bedrooms, with one SD that must absorb *all* location differences.
- **Hierarchical model (B):** each neighborhood first draws a location premium from Normal(0, σ_nbhd), then each house's log-price is drawn around the same line shifted by its neighborhood's premium.

Both models live in `code/models.py` and share identical priors on every common parameter.
In model A, `sigma` is a total SD (residual plus location spread); Gamma(2, 8)'s mean of 0.25
suits either reading.

| Parameter | Prior | Justification |
|-----------|-------|---------------|
| intercept (both) | Normal(log 400,000, 0.5) | Log-price of an average house; domain anchor, not the sample mean. ±2 SD ≈ $150k–$1.1M |
| beta_sqft (both) | Normal(0, 0.25) | Per 1 SD of sqft (~610 sq ft); ±2 SD = ±50% price |
| beta_bed (both) | Normal(0, 0.25) | Per 1 SD of bedrooms at fixed sqft; sign left open |
| sigma (both) | Gamma(2, 8) | SD on log scale, mean 0.25 (±25% scatter); avoids 0 and >80% scatter |
| sigma_nbhd (B) | Gamma(2, 8) | Between-neighborhood SD of the premium; avoids the near-zero funnel (no HalfCauchy) |
| nbhd_z (B) | Normal(0, 1), with `nbhd_effect = nbhd_z · sigma_nbhd` | Non-centered population distribution; many neighborhoods have 1–5 sales |

Sampling used nutpie with low-rank mass-matrix adaptation, 4 chains × 1,000 draws (+1,000 tuning).

## Prior Predictive Check

![Prior predictive (pooled)](pooled/prior_predictive.png)
![Prior predictive (hierarchical)](hierarchical/prior_predictive.png)

The prior predictive distribution shows the data the model would generate before seeing any observations, using only the priors. Plausible Bayesian models produce prior predictive samples that span — but do not wildly exceed — the range of the observed data. Tightly bunched priors that exclude the observed range indicate priors that are too narrow; priors that produce wildly implausible values (e.g., negative blood pressure, billion-dollar daily revenue) indicate priors that are too wide and should be tightened before sampling.

**Assessment:** The prior predictive prices are plausible and contain the observed range of $203k–$2.34M:
- **Pooled:** 1%–99% range $71k–$2.05M.
- **Hierarchical:** 1%–99% range $72k–$2.59M.

At most 0.4% of draws fall below $50k and at most 0.2% above $5M. The priors were not revised.

## Sampling and Convergence

| Diagnostic | Pooled | Hierarchical | Threshold | Status |
|------------|--------|--------------|-----------|--------|
| Max R-hat (all posterior variables, `azs.rhat`) | 1.003 | 1.005 | ≤ 1.01 | ✓ / ✓ |
| Min ESS (bulk) | 6,120 | 1,191 | ≥ 400 | ✓ / ✓ |
| Min ESS (tail) | 2,817 | 1,474 | ≥ 400 | ✓ / ✓ |
| Divergences | 0 | 0 | 0 | ✓ / ✓ |
| Tree-depth saturation / E-BFMI | 0% / OK | 0% / OK | — | ✓ / ✓ |

![Trace (pooled)](pooled/trace.png)
![Trace (hierarchical)](hierarchical/trace.png)

Rank-vline trace plots check chain mixing. Well-mixed chains show overlapping rank distributions across chains — the vertical lines (one per chain) sit close to the uniform expectation. Visible separation between chains, monotone drift, or stuck chains indicate non-convergence and the posterior should not be interpreted.

**Assessment:** `check_diagnostics.py` reports for both models: "All convergence diagnostics
passed (R-hat ≤ 1.01, ESS adequate, no divergences)". `diagnostics.json` stores R-hat max as
null when nothing is flagged, so the R-hat values above come from `azs.rhat`.

All refits were convergence-logged (14 CV refits plus 3 exact-LOO refits), and all have max
R-hat ≤ 1.006 and tail ESS ≥ 1,030. One CV refit (hierarchical, fold 7) had 1 divergence in
4,000 draws. Rerunning that fold with a new seed and with `target_accept=0.95` gave 0
divergences and a held-out ELPD of −2.72 and −2.74, vs −2.72 originally.

## Posterior

![Forest (shared parameters, both models)](comparison/forest_shared_params.png)

The forest plot shows posterior medians (points) and credible intervals (lines) for the parameters of interest. Wide intervals indicate parameters the data are only weakly informative for; narrow intervals concentrated away from zero indicate strong evidence in a direction.

Coefficients are per 1 SD of the predictor, on log-price.

| Parameter | Model | Mean | SD | 89% ETI | P(>0) | Truth |
|-----------|-------|------|----|---------|-------|-------|
| beta_sqft | pooled | 0.199 | 0.018 | [0.170, 0.229] | 1.00 | 0.183 |
| beta_sqft | hierarchical | 0.193 | 0.011 | [0.175, 0.210] | 1.00 | 0.183 |
| beta_bed | pooled | 0.034 | 0.018 | [0.006, 0.064] | 0.97 | 0.023 |
| beta_bed | hierarchical | 0.012 | 0.011 | [−0.005, 0.030] | 0.86 | 0.023 |
| sigma | pooled (total SD) | 0.267 | 0.009 | [0.254, 0.281] | — | 0.269 (residual + realized neighborhood spread; nominal 0.25) |
| sigma | hierarchical | 0.154 | 0.005 | [0.146, 0.162] | — | 0.150 |
| sigma_nbhd | hierarchical | 0.235 | 0.030 | [0.191, 0.287] | — | 0.200 |

**Substantive interpretation.**
- **Size premium:** each extra 1,000 sq ft raises price by about 39% [89% ETI 32%, 46%] in the pooled model and 37% [33%, 41%] in the hierarchical one (truth 35%). The hierarchical interval is ~40% tighter because location variation is no longer in the residual.
- **Bedrooms:** the effect is small in both models (+3.1% vs +1.1% per bedroom; truth +2.0%), and its sign is less certain once location is modelled.
- **Location premia:** these vary by about ±23% across neighborhoods for the same house.
- **Every 89% ETI covers its true value.**

![Shrinkage](comparison/shrinkage.png)

Neighborhoods with few sales are pulled toward the market average, with wide intervals; large
neighborhoods sit near the diagonal.

## Posterior Predictive Check

![Posterior predictive (pooled)](pooled/posterior_predictive.png)
![Posterior predictive (hierarchical)](hierarchical/posterior_predictive.png)

The posterior predictive distribution shows what the fitted model implies the data should look like. A well-fitting model produces replicated samples that closely overlap the observed data across the full range. Systematic discrepancies — the model under-predicts the tails, misses a mode, or over-disperses — indicate model misspecification and should be addressed before drawing conclusions.

![Grouped PPC (pooled)](pooled/ppc_tstat_nbhd_sd.png)
![Grouped PPC (hierarchical)](hierarchical/ppc_tstat_nbhd_sd.png)

**Assessment:** Both models reproduce the **marginal** distribution of log-price. The grouped
statistic is the SD across neighborhoods of the mean log-price, with observed value 0.275:

| Model | Replicated mean | 89% ETI | P(T_rep ≥ T_obs) |
|---|---|---|---|
| Pooled | 0.152 | [0.123, 0.185] | 0.000 (0 of 4,000 draws) |
| Hierarchical | 0.276 | [0.255, 0.300] | 0.52 |

The pooled model cannot generate the between-neighborhood spread. The hierarchical model's
pass is close to guaranteed, since the check reuses its fitted effects, so the informative
result is the pooled failure: missing structure that marginal checks cannot see.

## Calibration

![PIT ECDF (pooled)](pooled/pit_ecdf.png)
![PIT ECDF (hierarchical)](hierarchical/pit_ecdf.png)

The PIT-ECDF plot tests whether the model's predictive distribution is calibrated. It shows the ECDF of the PIT values minus the uniform CDF (ΔECDF); a calibrated model stays near zero, and the annotation gives the `pot_c` p-value. Above zero then below means intervals that are too narrow (over-confident); below then above means too wide (under-confident); a one-sided bulge means location bias. Say whether these are LOO-PIT or in-sample PPC-PIT values (`pit_method` in `calibration.json`); for discrete outcomes, note that the PIT is randomized.

![Coverage (pooled)](pooled/pit_coverage.png)
![Coverage (hierarchical)](hierarchical/pit_coverage.png)

The coverage plot asks the same question in coverage units: do nominal central predictive intervals (50%, 80%, 95%) contain that fraction of the observations? Above zero, intervals cover more than nominal (under-confident); below zero, less (over-confident).

**Assessment:** Both models are rated "well-calibrated" (LOO-PIT, `pot_c`, α = 0.01):

| Model | PIT p | Coverage p | Mean coverage deviation |
|---|---|---|---|
| Pooled | 0.48 | 0.45 | −0.003 |
| Hierarchical | 0.46 | 0.41 | −0.002 |

The pooled model's wide intervals are marginally honest, just much less sharp. LOO CRPS
(negated, higher is better) is −0.151 vs −0.090, a difference of 0.061 ± 0.004, with an SE
that treats houses as independent. This passed test does not establish calibration within
neighborhoods. The LOO-PIT and these metrics use full-data PSIS weights, which are not
corrected for the one high-k point (1 of 510).

## Model Comparison

**A. Observation-level PSIS-LOO: new houses in neighborhoods already in the data.**

| Model | ELPD (LOO) | SE | ΔELPD | dse (iid) | SE of Δ, clustered by neighborhood | p_worse | Weight | p_loo |
|-------|-----------|----|-------|-----------|------|---------|--------|-------|
| hierarchical | 211.9 | 15.8 | 0 | — | — | — | 0.993 | 33.7 |
| pooled | −52.1 | 16.0 | −264.0 | 17.6 | 54.8 | 1.00 | 0.007 | 4.3 |

![Compare](comparison/compare.png)
![Pointwise ELPD difference](comparison/pointwise_elpd_diff.png)

**B. Leave-neighborhood-out grouped 7-fold CV: neighborhoods never seen in training.**
This uses `azs.loo_kfold` with identical folds for both models and 5 neighborhoods per fold.
The held-out neighborhood effect is integrated out analytically.

| Model | ELPD (LOGO) | SE | ΔELPD | dse (iid) | SE of Δ, clustered by neighborhood | P(hier. worse), clustered | Weight |
|-------|------------|----|-------|-----------|------|---------|--------|
| hierarchical | −77.2 | 15.2 | 0 | — | — | — | 0.64 |
| pooled | −83.1 | 18.2 | −5.8 | 6.1 | 18.9 | 0.38 | 0.36 |

The default `p_worse` of 0.83 in `comparison_logo/compare.csv` assumes houses are independent;
do not quote it for grouped CV.

| Predictive metric (PSIS-LOO) | Pooled | Hierarchical |
|---|---|---|
| RMSE, log-price | 0.27 (±0.008) | 0.16 (±0.005) |
| MAE, log-price | 0.21 (±0.007) | 0.13 (±0.004) |
| Median absolute % error of LOO median price | 17.6% | 10.4% |
| LOO CRPS (negated; higher = better) | −0.151 (±0.005) | −0.090 (±0.003) |

**Assessment:**

- **Case A is robust.**
  - ΔELPD = 264 is 15 × the iid `dse` and 4.8 × the conservative neighborhood-clustered SE.
  - 84% of houses and 32 of 35 neighborhoods favour the hierarchical model. The three that favour the pooled model (N09, N23, N34) have 2–3 sales each.
  - Per house, the gain is +0.45 to +0.66 in neighborhoods with ≥ 4 sales and −0.11 in neighborhoods with 1–3 sales.
- **One LOO point needed an exact refit.**
  - Obs 498, the only sale in N33, had Pareto k = 0.76 > `good_k` = 0.70.
  - `azs.reloo` refit the model without it: elpd_i = 0.077, confirmed by an independent refit (analytic 0.078; Monte Carlo 0.096).
  - PSIS gave 0.171. Moment matching lowered k̂ to 0.44 but stayed 0.11 above the exact value, so the comparison uses the exact one. It moves the total by 0.1.
  - With it corrected, `azs.compare` raised no `diag_diff`/`diag_elpd` warnings.
- **Case B shows no detectable difference.** +5.8 is under 1 SE even with the optimistic iid `dse`. The clustered 95% interval is about [−31, +43], and the direction flips between folds (per-fold Δ from −9.5 to +16.6). This is expected: for an unseen neighborhood the hierarchical predictive SD, √(σ² + σ_nbhd²) ≈ 0.28, is essentially the pooled σ of 0.27.
- **Effective number of parameters.** p_loo = 33.7 is consistent with 5 top-level parameters plus 35 partially pooled effects.
- **Fairness.** Both models were fit to the same observations on the same outcome scale (checked by `assert_comparable`), with identical shared priors and identical CV folds.
- **Not causal.** This is about predictive accuracy only.

**Concrete consequence.** A 2,000 sq ft, 3-bed house, posterior predictive median [89% ETI]:

| Where | Pooled | Hierarchical | True median |
|---|---|---|---|
| N28 (60 sales) | $476k [$312k, $723k] | $573k [$449k, $730k] | $580k |
| N09 (2 sales) | $471k [$312k, $725k] | $396k [$298k, $534k] | $360k |
| New neighborhood (0 sales) | $476k [$312k, $723k] | $450k [$282k, $714k] | $425k (avg. neighborhood) |

The pooled model gives the same answer everywhere, about $100k too low in N28. The
hierarchical model is closer to the truth in known neighborhoods, with intervals 30–45%
narrower. For a brand-new neighborhood its interval is slightly wider, because it honestly
adds location uncertainty.

## Prior Sensitivity

![Prior sensitivity (pooled)](pooled/psense.png)
![Prior sensitivity (hierarchical)](hierarchical/psense.png)

| Parameter | Prior CJS (pooled / hier.) | Likelihood CJS (pooled / hier.) | Diagnostic |
|-----------|-----------|----------------|------------|
| intercept | 0.001 / 0.005 | 0.092 / 0.030 | Low / likelihood-driven |
| beta_sqft | 0.008 / 0.005 | 0.087 / 0.092 | Low / likelihood-driven |
| beta_bed | 0.005 / 0.004 | 0.092 / 0.116 | Low / likelihood-driven |
| sigma | 0.006 / 0.002 | 0.100 / 0.267 | Low / likelihood-driven |
| sigma_nbhd | — / 0.023 | — / 0.059 | Low / likelihood-driven |

**Assessment:**
- **Result:** no local power-scaling sensitivity was detected in the top-level priors (max prior CJS 0.023 < 0.05). The skill's rule was followed: only the top-level priors were power-scaled (`prior_var_names`).
- **The default run's flag is an artifact.** Scaling every prior term also scales the `nbhd_z ~ N(0,1)` population term, which flags sigma_nbhd at 0.615 (`psense_all_prior_terms.json`). In the non-centered form that term trades off one-for-one with sigma_nbhd. Scaling only the Gamma(2, 8) hyperprior gives 0.022.
- **Scope:** power-scaling is a local check. It does not test other prior families or whether the ELPD comparison itself depends on the priors.

## Limitations and Threats

1. **Synthetic data from a structure close to model B.** This is the most severe threat. On real data the gap's size will differ; its sign and the A-vs-B contrast follow from the structure. Resolution: run `code/compare_models.py` and the grouped checks on your data.
2. **Within-neighborhood correlation.** The iid `dse`/`p_worse` overstate certainty: clustering inflates the SE about threefold. Both are reported; case A survives the clustered SE and case B is null under either.
3. **Neighborhood effect correlated with house size.** Varying intercepts alone do not fully separate within- from between-neighborhood size effects. If the sqft coefficient itself matters, add a Mundlak term (the neighborhood mean of sqft) or varying slopes.
4. **Intercept and neighborhood offsets trade off.** corr(intercept, mean neighborhood effect) = −0.97, so only their sum is sharply identified (intercept SD 0.041 vs 0.012 pooled). This is harmless for prediction. ZeroSumNormal offsets would remove it, at the cost of a less natural new-neighborhood predictive.
5. **Leave-neighborhood-out CV is noisy.** It used 7 folds × 5 neighborhoods. More neighborhoods, or repeated grouped CV with new fold seeds, would tighten it.
6. **No time dimension.** Real sales drift over time, so use leave-future-out validation rather than LOO.

## Suggested Next Steps

`check_diagnostics.py` said "proceed" for the pooled model. For the hierarchical model it
flagged the k > 0.7 point and suggested a robust likelihood. That point was a single-sale
neighborhood, not an outlier, and the exact refit resolved it, so StudentT is not indicated.

1. **Run this on your InferenceData.**
   - Both files need `log_likelihood` (with nutpie, call `pm.compute_log_likelihood(idata, model=model)`) and `posterior_predictive`, for the same rows on the same outcome scale.
   - Run `python code/compare_models.py --idata pooled=pooled.nc --idata hierarchical=hier.nc --out my_comparison --groups-csv houses.csv --group-col neighborhood`.
   - If any Pareto k exceeds `good_k`, use `azs.reloo` (exact refits) rather than relying on moment matching alone.
2. **Decide by use case and report a clustered SE.**
   - For neighborhoods with sales history, pick the hierarchical model when its gain is several clustered SEs.
   - If many target houses are in new neighborhoods, also run `code/kfold_logo.py`.
   - If the comparison is close, average predictions with the stacking weights.
3. **Add the grouped posterior predictive check** (SD of neighborhood means) to the pooled model. If it fails, the model is missing structure even when its marginal PPC and LOO-PIT pass.
4. **If you need to interpret the sqft coefficient**, extend model B with a Mundlak term or varying slopes and compare again with the same tools.

## Appendix

- **Summaries and diagnostics:** `pooled/summary.csv`, `hierarchical/summary.csv` (`azs.summary`, 89% ETI); `*/diagnostics.json`, `*/calibration.json`, `*/check_report.json`.
- **Comparison outputs:** `comparison/` (`compare.csv`, `comparison.json`, `loo_remediation.json`, `clustered_se.json`, `coefficients_vs_truth.csv`, `example_predictions.csv`) and `comparison_logo/` (`compare.csv`, `kfold.json`, `pointwise_elpd.csv`, `folds.csv`, `fold7_robustness.json`).
- **Code (`../code/`):**
  - `simulate_data.py`, `models.py`, `fit_models.py`, `compare_models.py` (reusable CLI), `analyze_comparison.py`, `kfold_logo.py`, `wrappers.py` (`SamplingWrapper`), `cv_utils.py`, `clustered_se.py`, `check_logo_fold7.py`.
  - `tests/`: 16 tests covering comparability, the new-neighborhood marginal, fold integrity, and wrapper routing/ordering.
  - `run_all.sh` reproduces everything. A from-scratch rerun matched every number.
- **Seeds:** `sum(map(ord, "<name>"))` with names `house-prices-comparison-data-v1`, `-v1` (+0 pooled, +1 hierarchical), `-analysis-v1`, `-logo-v1`.
- **Software:** PyMC 6.3.2, nutpie 0.16.11, ArviZ 1.3.0 (arviz-stats 1.3.3, arviz-plots 1.3.2, arviz-base 1.3.1), NumPy 2.5.4, pandas 3.1.0.
