<!-- Saved by the eval orchestrator from the agent's final message: this harness blocks subagents from writing report files. -->

# Customer Churn Probability (synthetic data) — Bayesian Analysis Report

## Executive Summary

Churn is concentrated among new customers and customers who contact support. Holding the other predictors fixed, each **doubling of tenure** is associated with **0.67× the odds of churn (89% ETI 0.65–0.70)**, and each **extra support ticket** in the last 90 days with **1.35× the odds (1.29–1.42)**. These are associations, not causal effects. Every customer gets a churn probability with a credible interval (median 89% width: 3.9 percentage points). That interval reflects parameter uncertainty only: the misspecified linear model below had equally narrow intervals (median 4.2 pp) that contained the true probability for only 27% of customers. Held-out decile calibration shows no detectable miscalibration, though the check has little power (100 customers per decile; the misspecified model passes it too), and discrimination is moderate (AUC 0.71).

The most important caveat: **the data are synthetic**, and I wrote the simulator with a log-tenure term, so the log-tenure model is correctly specified by construction. The comparison with the "all predictors linear" model shows that the checks *can detect a planted misspecification*, not that log-tenure is right for real churn. That linear model passed every automated diagnostic while under-predicting new-customer churn by about 12–14 points. Only per-predictor checks and the LOO comparison caught it, so on real data the shape of the tenure effect has to be re-checked, not assumed.

## Data and Question

| | |
|---|---|
| Source | **Synthetic.** No data file was provided, so `generate_data.py` simulated 5,000 customers matching the description (seed `sum(map(ord, "churn-synthetic-data-v1"))`). The true coefficients sit in `data/ground_truth.json`, and only the final recovery step (`06_recovery.py`) reads them. |
| Sample size | 5,000 customers: 4,000 used for fitting, 1,000 held out for evaluation (seeded random split) |
| Key variables | `churned` (0/1 outcome; 28.7% overall, 28.4% train, 29.8% test); `age` (years, 18–80); `tenure_months` (1–72, right-skewed, median 14; 151 customers sit at the 72-month cap); `monthly_spend` ($11–$254, right-skewed, median $55); `support_tickets_last_90d` (count 0–8; 53% are zero) |
| Question | What is each customer's probability of churning, with honest uncertainty, given these four predictors? And how is each predictor associated with churn? |

There are no missing values or duplicate IDs. The predictors are only weakly correlated (largest Spearman ρ = 0.18, between tenure and spend). Predictors are standardized with **training-set** means and SDs, and held-out or new customers are transformed with those same training statistics. In the final model, tenure enters as log(tenure_months), because churn falls roughly linearly in *log*-tenure (figure below, training customers only).

**Disclosure:** in this run, the EDA that motivated log-tenure first used all 5,000 rows, including the later test set, and I already knew the simulator's form. The held-out comparison is therefore not fully independent of the model choice. The code now draws the EDA from training rows only, and the pattern is unchanged.

![EDA](eda_churn_by_predictor.png)

## Model Specification

![Model graph](model_graph.png)

The model graph shows the directed structure of the generative process. Plates indicate replicated structure (e.g., over observations or groups). Shaded nodes are observed; unshaded nodes are latent parameters or hyperparameters with priors.

**Generative story.** Each customer has a latent churn log-odds: a baseline plus additive contributions from age, log-tenure, monthly spend and recent support tickets (each standardized). The inverse-logit of that log-odds is the customer's churn probability. Whether the customer churned is then a single Bernoulli draw with that probability: `churned_i ~ Bernoulli(p_i)`, `logit(p_i) = intercept + Σ_j beta_j · z_ij`.

Two candidate specifications differ only in how tenure enters: on its raw scale (**linear**, the literal request) or as log(tenure) (**log-tenure**). The log-tenure model is the final model, and all figures in this report root are for it. The linear model's artifacts are in `linear/`.

| Parameter | Prior | Justification |
|-----------|-------|---------------|
| `intercept` | Normal(−1.4, 1) | Log-odds of churn for a customer at the average predictor values. Centred on logit(0.20); 94% of the prior mass covers churn probabilities of 3.6%–61.8%, the range of typical subscription churn. A domain prior, not set from the data. |
| `beta[age]`, `beta[tenure_months]`, `beta[monthly_spend]`, `beta[support_tickets_last_90d]` | Normal(0, 1) | Change in log-odds per 1 SD of the standardized predictor. 94% of the mass lies on per-SD odds ratios between about 1/7 and 7: strong but plausible behavioural associations. Tightened from the generic Normal(0, 1.5) after the prior predictive check below. |

## Prior Predictive Check

![Prior predictive](prior_predictive.png)

The prior predictive distribution shows the data the model would generate before seeing any observations, using only the priors. Plausible Bayesian models produce prior predictive samples that span — but do not wildly exceed — the range of the observed data. Tightly bunched priors that exclude the observed range indicate priors that are too narrow; priors that produce wildly implausible values (e.g., negative blood pressure, billion-dollar daily revenue) indicate priors that are too wide and should be tightened before sampling.

For a binary outcome, `plot_ppc_dist` collapses to a flat 0/1 line. The figure above therefore shows the prior predictive **churn rate** of each simulated dataset (`plot_ppc_tstat`, mean), and `prior_predictive_probs.png` shows the pooled per-customer probabilities. The `_wide` files show the same for the rejected prior.

| Coefficient prior | Churn rate, 5th / 50th / 95th pct. | Datasets with >25% of customers at p < 1% or > 99% | Draws with a per-SD odds ratio > 20 |
|---|---|---|---|
| Normal(0, 1.5) (generic) | 14% / 34% / 56% | 23.6% | 19.8% |
| **Normal(0, 1) (chosen)** | 11% / 29% / 52% | **3.6%** | **0.6%** |

(These figures are for the linear design matrix; the log-tenure numbers are 3.2% and 1.0%. All are in `prior_predictive.json`.)

**Assessment:** With the chosen priors, simulated churn rates span a plausible 11%–52%, and near-deterministic datasets are rare (3.6%). The generic Normal(0, 1.5) prior produced such datasets 23.6% of the time, above the 10% implausibility rule. **I revised the coefficient prior to Normal(0, 1) after this check, before any fitting.**

## Sampling and Convergence

Sampler: nutpie with low-rank mass-matrix adaptation, 4 chains × 500 draws after 1,000 tuning steps (2,000 draws). The last column gives the linear model's values for reference.

| Diagnostic | Value | Threshold | Status | Linear model |
|------------|-------|-----------|--------|--------------|
| Max R-hat | 1.003 | ≤ 1.01 | ✓ | 1.006 ✓ |
| Min ESS (bulk) | 2,229 | ≥ 100 × n_chains = 400 | ✓ | 2,427 ✓ |
| Min ESS (tail) | 1,460 | ≥ 400 | ✓ | 1,555 ✓ |
| Divergences | 0 | 0 (or near zero) | ✓ | 0 ✓ |

Tree-depth saturation: 0 draws. E-BFMI: no failing chains. `diagnose_model.py` leaves `rhat.max` as `null` while marking R-hat ok, so the max R-hat above comes from `azs.summary` (`summary.csv`).

![Trace](trace.png)

Rank-vline trace plots check chain mixing. Well-mixed chains show overlapping rank distributions across chains — the vertical lines (one per chain) sit close to the uniform expectation. Visible separation between chains, monotone drift, or stuck chains indicate non-convergence and the posterior should not be interpreted.

(`trace.png` is the ArviZ 1.x trace view; the rank-ECDF view is `logtenure/rank.png`.)

**Assessment:** From `check_diagnostics.py`: *"All convergence diagnostics passed (R-hat ≤ 1.01, ESS adequate, no divergences)"*, rating **excellent**, for both models. In the main run, the rank-ECDF p-values for spend (0.04) and tickets (0.03) were lowish, though they pass at α = 0.01. I refit with two other seeds at 1,000 draws per chain (`checks/rank_seed_check.py`, output in `checks/rank_seed_check.txt`): the p-values for those two parameters became 0.44–0.79, and the posterior means agreed with the main run to within about 0.001. The low values were chance, not a mixing problem.

## Posterior

![Forest](forest.png)

The forest plot shows posterior medians (points) and credible intervals (lines) for the parameters of interest. Wide intervals indicate parameters the data are only weakly informative for; narrow intervals concentrated away from zero indicate strong evidence in a direction.

Log-tenure model, standardized scale (log-odds per 1 training-SD; tenure is per SD of log-tenure):

| Parameter | Mean | SD | 89% ETI | P(>0) |
|-----------|------|----|---------|-------|
| intercept | −1.042 | 0.037 | [−1.102, −0.982] | 0.000 |
| beta[age] | −0.226 | 0.038 | [−0.286, −0.165] | 0.000 |
| beta[tenure_months] (log) | −0.616 | 0.039 | [−0.679, −0.555] | 0.000 |
| beta[monthly_spend] | 0.284 | 0.037 | [0.226, 0.342] | 1.000 |
| beta[support_tickets_last_90d] | 0.339 | 0.035 | [0.285, 0.395] | 1.000 |

P(>0) is computed from 2,000 draws. A value of 0.000 or 1.000 means every draw had the same sign (the posterior probability of the opposite sign is below about 1/2,000).

Interpretable scales (`effects.csv`). The second column is the average change in predicted churn probability across the 4,000 training customers when only that predictor is shifted:

| Change | Odds ratio (mean, 89% ETI) | Avg. change in churn probability (89% ETI) |
|---|---|---|
| +10 years of age | 0.84 (0.80–0.88) | −3.1 pp (−3.9 to −2.3) |
| Doubling of tenure | 0.67 (0.65–0.70) | −6.6 pp (−7.2 to −6.1) |
| +$10 monthly spend | 1.12 (1.09–1.15) | +2.1 pp (+1.7 to +2.5) |
| +1 support ticket (last 90 d) | 1.35 (1.29–1.42) | +5.7 pp (+4.8 to +6.7) |

These shifts partly extrapolate. Doubling tenure moves 16.7% of training customers past the observed 72-month maximum, which is itself a censored cap; +10 years moves 1.7% past age 80. Under 0.1% are pushed past the maximum for spend and tickets.

**Substantive interpretation.** All four directions are unambiguous: every posterior draw has the same sign. Tenure has the largest *per-SD* association, while per doubling of tenure and per extra ticket the average changes are similar (−6.6 vs +5.7 pp). Under the model's log-scale assumption, any doubling of tenure (1→2 months or 24→48) multiplies the odds by the same factor. In percentage points the early doublings matter more, because early churn probabilities are higher, so churn risk is front-loaded in a customer's first months. Higher spend and younger age are associated with modestly higher churn. These are **predictive associations, not causal effects**. Tickets are likely a symptom of dissatisfaction, so suppressing them would not reduce churn. Spend may proxy for plan or contract type, which is not in the data.

## Posterior Predictive Check

![Posterior predictive](posterior_predictive.png)

The posterior predictive distribution shows what the fitted model implies the data should look like. A well-fitting model produces replicated samples that closely overlap the observed data across the full range. Systematic discrepancies — the model under-predicts the tails, misses a mode, or over-disperses — indicate model misspecification and should be addressed before drawing conclusions.

For a binary outcome, the informative PPC is the PAVA calibration curve shown above (`azp.plot_ppc_pava`). I also ran a **grouped PPC by predictor**: for each decile of age, tenure and spend, and each ticket count 0–5+ (36 bins), the observed churn rate is compared with its posterior predictive distribution (`grouped_ppc.csv`, `criticism.json`).

| | Log-tenure (final) | Linear |
|---|---|---|
| Bins with extreme PPC p-value (< 0.025 or > 0.975) | **0 / 36** | **6 / 36, all tenure** |
| Largest binned residual (observed − predicted rate) | 3.8 pp | 14.2 pp |

![Binned residuals, log-tenure](logtenure/binned_residuals.png)
![Binned residuals, linear](linear/binned_residuals.png)

**Assessment:** The log-tenure model reproduces the data: its PAVA curve stays within its band around the diagonal, no predictor bin is extreme, and the binned residuals stay inside ±2 binomial SE. The linear model fails in a systematic way.
- Customers in months 1–3 (mean 2) churned at 50.7% against 36.4% predicted.
- Customers at 12–33 months were over-predicted by 5–7 points.
- The longest-tenured (48–72 months, mean 62) churned at 17.0% against 10.6% predicted.

This U-shaped residual pattern is the signature of a straight line forced through a convex relationship. These in-sample checks are conservative, so the extreme bins are real evidence of misfit.

## Calibration

![PIT ECDF](pit_ecdf.png)

The PIT-ECDF plot tests whether the model's predictive distribution is calibrated. It shows the ECDF of the PIT values minus the uniform CDF (ΔECDF); a calibrated model stays near zero, and the annotation gives the `pot_c` p-value. Above zero then below means intervals that are too narrow (over-confident); below then above means too wide (under-confident); a one-sided bulge means location bias. Say whether these are LOO-PIT or in-sample PPC-PIT values (`pit_method` in `calibration.json`); for discrete outcomes, note that the PIT is randomized.

![Coverage](pit_coverage.png)

The coverage plot asks the same question in coverage units: do nominal central predictive intervals (50%, 80%, 95%) contain that fraction of the observations? Above zero, intervals cover more than nominal (under-confident); below zero, less (over-confident).

**Assessment:** From `check_diagnostics.py`: *"Calibration is excellent — well-calibrated"*.
- These are **LOO-PIT** values (`pit_method = loo_pit`), randomized because the outcome is binary.
- The `pot_c` p-values are 0.46 (PIT) and 0.36 (coverage) at α = 0.01, and the mean coverage deviation is −0.0005.
- LOO is reliable: the max Pareto k is 0.20, below the 0.70 threshold.

**But the misspecified linear model also passed** (p = 0.43 / 0.43, rated "excellent"). Marginal LOO-PIT on a binary outcome cannot see a functional-form error that averages out across customers. It is a necessary check, not a sufficient one.

Held-out deciles (`heldout_calibration_deciles.csv`), mean predicted vs observed churn: 10/7, 14/14, 17/18, 20/18, 23/26, 27/33, 31/36, 37/34, 46/53 and 61/59 (%). There are 100 customers per decile, so binomial noise is about ±9 pp. The pattern shows no detectable miscalibration, but the check has little power: the linear model passes it too.

## Model Comparison

| Model | ELPD (LOO) | SE | ΔELPD | dse | p_loo | Weight |
|-------|------|----|-------|-----|-------|--------|
| log-tenure | −2171.5 | 30.8 | 0 | — | 4.9 | 1.00 |
| linear | −2222.8 | 30.2 | −51.4 | 8.6 | 5.4 | 0.00 |

Held-out comparison on the 1,000 test customers. Differences are paired over customers, with SEs in parentheses:

| Model | Mean log score | Brier | AUC |
|---|---|---|---|
| Base rate only (train churn 28.4%) | −0.610 | 0.209 | 0.50 |
| linear | −0.555 | 0.187 | 0.703 |
| **log-tenure** | **−0.548** | **0.184** | **0.715** |
| log-tenure − linear | +0.0072 (SE 0.0044) | −0.0026 (SE 0.0019) | +0.012 (bootstrap SE 0.0065) |
| log-tenure − base rate | +0.062 (SE 0.010) | −0.025 (SE 0.004) | — |

**Assessment:** LOO prefers log-tenure by 51.4 ELPD, about 5.9 times the standard error of the difference. `p_worse` is 1.0, `diag_diff` is empty, and every Pareto k is below 0.26. The preference holds up against its uncertainty and agrees with the grouped PPC.

On the 1,000 held-out customers every metric points the same way, but each margin is **within about 2 SE** (log score z = 1.65). Months 1–3 hold only 12.9% of test customers but supply 64% of the held-out log-score gain (4.6 of 7.2); tenure ≥ 48 months supplies another 16%. Predicted probabilities differ by more than 3 pp for 65% of test customers, yet a 1,000-customer test set cannot by itself separate models this close in *average* fit.

Both models beat the base rate decisively (log-score z ≈ 6). I chose log-tenure on three grounds: LOO, the PPC, and the domain argument that churn hazard flattens with tenure. Ground truth agrees only by construction.

## Prior Sensitivity

![Prior sensitivity](psense.png)

| Parameter | Prior CJS | Likelihood CJS | Diagnostic |
|-----------|-----------|----------------|------------|
| intercept | 0.001 | 0.090 | Likelihood-driven ✓ |
| beta[age] | 0.001 | 0.080 | Likelihood-driven ✓ |
| beta[tenure_months] | 0.004 | 0.082 | Likelihood-driven ✓ |
| beta[monthly_spend] | 0.002 | 0.079 | Likelihood-driven ✓ |
| beta[support_tickets_last_90d] | 0.002 | 0.094 | Likelihood-driven ✓ |

**Assessment:** From `check_diagnostics.py`: *"Prior sensitivity: low sensitivity (flagged: none)"*. Every prior CJS is ≤ 0.004, far below 0.05. With 4,000 customers and 5 parameters the data dominate, so the conclusions do not depend on the priors, including the tightening to Normal(0, 1). Likelihood CJS above 0.05 just means the posterior responds to the data, the expected "likelihood-driven" pattern. The linear model gives the same picture (`linear/psense.json`).

## Predictions with Uncertainty

Every test customer has a posterior churn probability: the posterior **mean** of p_i, together with its SD and 89% ETI (`predictions_test.csv`). Illustrative profiles (`example_profiles.csv`):

![Example profiles](example_profiles.png)

| Profile | Age | Tenure (mo) | Spend | Tickets | P(churn), mean | 50% ETI | 89% ETI |
|---|---|---|---|---|---|---|---|
| A: new, high spend, 3 tickets | 28 | 2 | $95 | 3 | 0.79 | 0.78–0.81 | 0.76–0.82 |
| B: new, typical spend, 0 tickets | 40 | 2 | $55 | 0 | 0.44 | 0.43–0.45 | 0.41–0.47 |
| C: 1 year, typical, 0 tickets | 43 | 12 | $55 | 0 | 0.21 | 0.21–0.22 | 0.20–0.22 |
| D: 4 years, 0 tickets | 55 | 48 | $65 | 0 | 0.10 | 0.09–0.10 | 0.09–0.11 |
| E: 4 years, 4 tickets | 55 | 48 | $65 | 4 | 0.27 | 0.25–0.29 | 0.23–0.31 |

How to read these intervals:
- **They describe uncertainty about the probability, not about the outcome.** Customer C's churn probability is about 21% (89% ETI 20–22%). Whether C actually churns is still roughly a 1-in-5 event.
- **They are narrow because the model is small and the data plentiful.** Across the test set the median 89% width is 3.9 pp, the 90th percentile 7.3 pp and the maximum 15.7 pp. The widest intervals belong to unusual profiles (5–7 tickets, or spend above $150) and to probabilities near 0.5.
- **They do not include model-structure uncertainty.** The misspecified linear model's intervals were just as narrow (median 4.2 pp) and contained the true probability for only 27% of test customers.

To score new customers, use the saved training standardizer and PyMC's `set_data`, as `05_heldout_and_predictions.py` does:

    with build_model(X_train, y_train, train_ids):
        pm.set_data({"X": standardizer.transform(new_df)}, coords={"customer": new_ids})
        preds = pm.sample_posterior_predictive(idata, var_names=["churn_prob"], predictions=True)
    p_mean = preds.predictions["churn_prob"].mean(("chain", "draw"))   # mean, never median

Do not extrapolate far outside the training ranges (tenure 1–72 months, tickets 0–8, spend $11–$254).

## Ground-Truth Recovery (synthetic data only)

Because the data are simulated, the true coefficients and each customer's true churn probability are known. `06_recovery.py` reads them only after the analysis was finished.

| Parameter (model scale) | True | Posterior mean | 89% ETI | Inside? |
|---|---|---|---|---|
| intercept | −1.056 | −1.042 | [−1.102, −0.982] | ✓ |
| beta[age] | −0.243 | −0.226 | [−0.286, −0.165] | ✓ |
| beta[tenure_months] (log) | −0.592 | −0.616 | [−0.679, −0.555] | ✓ |
| beta[monthly_spend] | 0.301 | 0.284 | [0.226, 0.342] | ✓ |
| beta[support_tickets_last_90d] | 0.336 | 0.339 | [0.285, 0.395] | ✓ |

On the 1,000 test customers, against their true churn probabilities:

| | Log-tenure | Linear |
|---|---|---|
| Mean absolute error | 0.54 pp | 4.45 pp |
| Max absolute error | 2.7 pp | 21.6 pp |
| Mean error, tenure ≤ 3 months (n = 129) | +1.3 pp | −11.7 pp |
| Share of true p inside the customer's 89% ETI | 100% | 26.7% |

This is a pipeline sanity check on **one** dataset, not a calibration proof. The 100% reflects that this posterior sits close to the truth (all |z| ≤ 0.63). Coverage across customers is not independent, because every customer's interval depends on the same 5 parameters. Simulation-based calibration was not run. Because I wrote the simulator, log-tenure's advantage is by construction. What this section does show is **how far wrong** a model can be while passing the automated checks.

## Limitations and Threats

Ranked by severity:

1. **Synthetic data with a planted functional form.** Log-tenure is correct by construction. On real data the shape of the tenure effect (log, a plateau, renewal spikes at 12 or 24 months) and any interactions are unknown. *If violated:* probabilities for new or long-tenured customers are biased; the linear model was off by −11.7 pp for new customers. *Resolution:* rerun on the real table, keep the per-predictor grouped PPC, and compare a flexible smooth of tenure (spline or HSGP) with log-tenure by LOO.
2. **Feature timing and leakage.** If `support_tickets_last_90d` (or spend) is measured over a window that overlaps the churn event, such as cancellation calls, the feature partly encodes the outcome. *If violated:* the tickets association and the AUC are overstated. *Resolution:* fix a prediction date, build every feature strictly before it, and define churn strictly after it.
3. **No churn horizon, and survivorship.** The data are a cross-sectional snapshot. "Probability of churn" is not tied to a time window, long-tenure customers are survivors, and the 151 customers at 72 months are right-censored on tenure. *If violated:* the tenure association mixes selection with hazard. *Resolution:* use a discrete-time hazard (survival) model with an explicit horizon.
4. **Omitted variables; the model is not causal.** Contract type, plan, price changes, promotions and competitor offers are absent. *If the model is used for interventions:* the spend and ticket associations may reflect plan type or dissatisfaction rather than levers. *Resolution:* add plan and contract variables (possibly with partial pooling), and use a causal design for intervention questions.
5. **Interval scope.** The intervals cover parameter uncertainty only. They are narrow (median 3.9 pp), so they do not protect against a wrong model structure.
6. **Moderate discrimination and a small test set.** The held-out AUC is 0.71. With 1,000 test customers the SE is about 0.015 on a single model's mean log score, and about 0.004 on the paired log-tenure − linear difference, so held-out comparisons of close models are under-powered.

## Suggested Next Steps

`check_diagnostics.py` returned a single next step for **both** models: *"All diagnostics are within acceptable bounds — proceed to interpretation."* **I override this for the linear model**, which the grouped PPC and LOO (ΔELPD −51.4 ± 8.6) show to be misspecified in tenure. The harness's checks (convergence, Pareto k, marginal LOO-PIT, prior sensitivity) cannot detect a functional-form error in a binary model. For the log-tenure model the verdict stands.

1. **On real data, rerun `run_all.sh` and inspect the binned residuals and grouped PPC before trusting any harness "excellent".** Fit a smooth tenure term (spline or HSGP) alongside log-tenure and compare by LOO.
2. **Audit feature timing** for tickets and spend against the churn date before any deployment.
3. **If the question is "who churns in the next N months?", refit as a discrete-time hazard model** with the same priors and checks.
4. **Refit the chosen model on all 5,000 customers for deployment**, and monitor decile calibration on each new cohort.
5. If plan, contract or region data exist, **add them with partial pooling** and check whether the spend and ticket associations shrink.

## Appendix

**Full posterior summary, final log-tenure model** (`summary.csv`, from `azs.summary`, 89% ETI):

| | mean | sd | eti89_lb | eti89_ub | ess_bulk | ess_tail | r_hat | mcse_mean |
|---|---|---|---|---|---|---|---|---|
| intercept | −1.042 | 0.037 | −1.102 | −0.982 | 3211 | 1697 | 1.000 | 0.0007 |
| beta[age] | −0.226 | 0.038 | −0.286 | −0.165 | 2901 | 1670 | 1.002 | 0.0007 |
| beta[tenure_months] | −0.616 | 0.039 | −0.679 | −0.555 | 2767 | 1812 | 1.003 | 0.0007 |
| beta[monthly_spend] | 0.284 | 0.037 | 0.226 | 0.342 | 2229 | 1460 | 1.001 | 0.0008 |
| beta[support_tickets_last_90d] | 0.339 | 0.035 | 0.285 | 0.395 | 2629 | 1729 | 1.002 | 0.0007 |

**Linear model** (`linear/summary.csv`): intercept −1.032 (0.038); beta age −0.223 (0.037), tenure −0.547 (0.046), spend 0.242 (0.037), tickets 0.327 (0.037); max R-hat 1.006.

**Training standardization (log-tenure):** age mean 43.2, SD 12.6; log(tenure) mean 2.520 (geometric mean 12.4 months), SD 1.076; spend mean $59.63, SD $25.11; tickets mean 0.804, SD 1.120. The intercept corresponds to a 26% churn probability at these averages.

**Seeds:** `RANDOM_SEED = sum(map(ord, "churn-logistic-v1"))`, with per-step generators derived from it (`config.rng_for`); split `sum(map(ord, "churn-train-test-split"))`; data `sum(map(ord, "churn-synthetic-data-v1"))`.

**Reproducibility:** two independent from-scratch runs of `run_all.sh` agree on all 31,437 numeric values in the results' JSON and CSV files (`checks/reproducibility.txt`, 0 mismatches). The seed-robustness check is part of `run_all.sh`, and its output is saved in `checks/rank_seed_check.txt`.

**Software:** Python 3.12.12, PyMC 6.3.2, nutpie 0.16.11, ArviZ 1.3.0 (arviz-stats 1.3.3, arviz-plots 1.3.2), NumPy 2.5.4.

**Code** (`outputs/`): `run_all.sh` runs everything in order, using the skill's `diagnose_model.py`, `calibration_check.py` and `check_diagnostics.py`. The pipeline is `generate_data.py`, `01_eda.py` through `06_recovery.py`, and `checks/`. Pure logic lives in `churn_lib.py`, unit-tested by `tests/test_churn_lib.py` (12 tests). In `05_heldout_and_predictions.py`, a parity assertion checks that held-out `set_data` probabilities equal a hand computation on sampled draws. InferenceData: `logtenure/inference_data.nc` (final) and `linear/inference_data.nc`.
```
