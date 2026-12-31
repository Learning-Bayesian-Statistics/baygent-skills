<!-- Saved by the eval orchestrator from the agent's final message: this harness blocks subagents from writing report files. -->

# Daily Support Tickets: What Drives the Spikes? — Bayesian Analysis Report

> **Synthetic data.** No data file was provided, so this analysis runs on a simulated 180-day dataset built to match the description (most days 5–15 tickets, spikes to 40+, variance well above the mean). The workflow and code carry over unchanged to real data; **the numbers below describe the simulation, not your company.** I wrote the simulator, so I knew its structure (day-after-release spillover, linear trend, two unrecorded incident days) when I specified the extended model M2. The true parameter *values* were used only after fitting, for a recovery check (Appendix). Selecting M2 was therefore not a blind test.

## Executive Summary

Spikes line up with product releases. Release days see **about 3.1× the tickets of an otherwise similar day (89% ETI 2.5–3.7×)**, and the next day still runs **about 1.4× (1.13–1.72×)**. On a typical weekday the model puts the chance of 40+ tickets at **~35% with a release against ~0.1% without one**. Five of the six observed 40+ days were release days. The sixth (Wed 2026-07-08: 42 tickets against ~11 expected) is not explained by releases or the weekly pattern: leaving it out of the fit, the model rates 42+ on that day at about 1 in 12,000. Overdispersion is real: a Poisson model reproduces neither the spread nor the spikes, while a negative-binomial model is well calibrated. Caveats:
- Release dates are planned, not randomized, so "3.1×" is an association conditional on day of week and trend. It is not a proven causal effect.
- These data cannot reliably rank the weekdays against each other.

## Data and Question

| | |
|---|---|
| Source | Synthetic, from `tickets.simulate_tickets(seed=3088)`; saved to `data/tickets.csv` |
| Sample size | 180 consecutive days (2026-04-27 → 2026-10-23) |
| Key variables | `tickets` (daily count, outcome); `day_of_week` (Mon–Sun); `release` (1 if a product release shipped that day). Derived: `post_release` (release on the previous day), `time_std` (standardized day index) |
| Question | How much do releases and day of week shift daily ticket volume, and which of them explains the 40+ spikes? |

Mean 11.6 tickets/day, variance 88.3: a variance-to-mean ratio of **7.6**, against 1 for Poisson. 61% of days fall in 5–15; 6 days reach 40+ (max 53). There were 16 release days (Tue 6, Thu 4, Wed 3, Fri 2, Mon 1, none on weekends), averaging 32.8 tickets against 9.5 on other days. No missing values. See `eda_timeseries.png` and `eda.json`.

## Model Specification

![Model graph](model_graph.png)

The model graph shows the directed structure of the generative process. Plates indicate replicated structure (e.g., over observations or groups). Shaded nodes are observed; unshaded nodes are latent parameters or hyperparameters with priors.

**Generative story.** Each day has an expected ticket volume. It starts from a weekly baseline, is scaled up or down by the day of the week, multiplied again on release days and on the day after a release, and drifts slowly over the six months. The day's actual count is then drawn around that expectation with **more scatter than Poisson** (negative binomial), which is how "normal" days can still land well above or below average.

```
tickets_t ~ NegativeBinomial(mu_t, nb_alpha),   Var = mu + mu² · overdispersion²
log mu_t  = intercept + dow_effect[dow_t] + beta_release · release_t
            + beta_post_release · release_{t-1} + beta_trend · time_std_t
```

Three models share these priors and the log link:
- **M0 `poisson`**: day of week + release, Poisson. The baseline that "variance > mean" argues against.
- **M1 `negbin`**: day of week + release, negative binomial. The model with the predictors you named.
- **M2 `negbin_ext`** (**reported model**): M1 + day-after-release spillover + linear trend. See Model Comparison for why it is reported and where that departs from the plan.

| Parameter | Prior | Justification |
|-----------|-------|---------------|
| `intercept` | Normal(log 9, 0.5) | Log tickets on an average non-release day. You said most days have 5–15, so 94% of prior mass sits on ~3.5–23/day |
| `dow_effect` | ZeroSumNormal(σ = 0.5) | Weekday deviations that sum to zero, so the intercept stays the weekly average. Allows a day to be ~2.7× busier or quieter at 2σ |
| `beta_release` | Normal(0, 1) | Centred on "no effect". 94% of mass covers a 0.15×–6.6× multiplier, wide enough for 40+ spikes from a ~10 baseline |
| `beta_post_release` | Normal(0, 0.5) | Spillover is expected to be smaller than the release itself (94% within 0.4×–2.6×) |
| `beta_trend` | Normal(0, 0.3) per SD of time (~52 days) | At most ~2.6× growth or decline over 6 months at 2σ, generous for a SaaS customer base |
| `overdispersion` = 1/√`nb_alpha` | Exponential(1) | 0 is Poisson, the nested base model. A prior with mass near 0 shrinks toward Poisson unless the data insist (PC-prior style); the tail still allows heavy overdispersion. Deliberately not named `alpha` (arviz-plots psense crash) |

## Prior Predictive Check

![Prior predictive](prior_predictive.png)

The prior predictive distribution shows the data the model would generate before seeing any observations, using only the priors. Plausible Bayesian models produce prior predictive samples that span — but do not wildly exceed — the range of the observed data. Tightly bunched priors that exclude the observed range indicate priors that are too narrow; priors that produce wildly implausible values (e.g., negative blood pressure, billion-dollar daily revenue) indicate priors that are too wide and should be tightened before sampling.

**Assessment:** The priors pass the rule set before fitting (fewer than 10% of simulated days above 200 tickets, i.e. 20× a normal day): only **0.27%** of M2's prior-predictive days exceed 200. Simulated dataset means span 4.5–25.8 (5–95%; observed 11.6) and variance/mean ratios span 2.8–157 (observed 7.6), so the observed ECDF (black) sits inside the prior envelope. The priors are broad but not absurd. They allow ~15% zero days, more than seems likely, but not "clearly implausible". Priors were not revised. Numbers for all three models are in `prior_predictive.json`.

## Sampling and Convergence

nutpie with low-rank mass-matrix adaptation, 4 chains × 1,000 draws (1,000 tuning), seed 2917, 25 s wall time.

| Diagnostic | Value | Threshold | Status |
|------------|-------|-----------|--------|
| Max R-hat | 1.003 (1.004 including `mu`) | ≤ 1.01 | ✓ |
| Min ESS (bulk) | 4,723 | ≥ 100 × n_chains (400) | ✓ |
| Min ESS (tail) | 2,872 | ≥ 100 × n_chains (400) | ✓ |
| Divergences | 0 | 0 (or near zero) | ✓ |

Other checks:
- No draw hit the maximum tree depth, and E-BFMI is fine on all chains.
- Max R-hat comes from `azs.summary`, because `diagnose_model.py` reports only flagged parameters and flagged none.
- M0 and M1 are equally clean: max R-hat 1.002 and 1.003, 0 divergences.

![Trace](trace.png)

Rank-vline trace plots check chain mixing. Well-mixed chains show overlapping rank distributions across chains — the vertical lines (one per chain) sit close to the uniform expectation. Visible separation between chains, monotone drift, or stuck chains indicate non-convergence and the posterior should not be interpreted.

**Assessment:** All convergence diagnostics passed (R-hat ≤ 1.01, ESS adequate, no divergences). The four chains overlap without drift (`trace.png`, `rank.png`). Posterior correlations are mild: max |r| = 0.36 (intercept vs spillover), and release vs any weekday |r| ≤ 0.20 (`identifiability.json`, `pair.png`). The release effect is therefore separately identified from the weekly pattern, even though releases cluster on Tue–Thu.

## Posterior

![Forest](forest.png)

The forest plot shows posterior medians (points) and credible intervals (lines) for the parameters of interest. Wide intervals indicate parameters the data are only weakly informative for; narrow intervals concentrated away from zero indicate strong evidence in a direction.

| Parameter | Mean | SD | 89% ETI | P(>0) |
|-----------|------|----|---------|-------|
| `beta_release` | 1.12 | 0.12 | [0.93, 1.32] | 1.00 |
| `beta_post_release` | 0.34 | 0.13 | [0.12, 0.54] | 0.996 |
| `beta_trend` (per SD of time) | 0.047 | 0.040 | [−0.016, 0.111] | 0.88 |
| `intercept` | 2.18 | 0.04 | [2.11, 2.25] | 1.00 |
| `dow_effect[Mon]` | 0.06 | 0.09 | [−0.08, 0.21] | — |
| `dow_effect[Tue]` | 0.23 | 0.09 | [0.09, 0.37] | — |
| `dow_effect[Wed]` | 0.30 | 0.09 | [0.16, 0.44] | — |
| `dow_effect[Thu]` | 0.13 | 0.09 | [−0.01, 0.27] | — |
| `dow_effect[Fri]` | 0.12 | 0.09 | [−0.02, 0.27] | — |
| `dow_effect[Sat]` | −0.38 | 0.10 | [−0.54, −0.21] | — |
| `dow_effect[Sun]` | −0.46 | 0.11 | [−0.63, −0.30] | — |
| `overdispersion` | 0.40 | 0.04 | [0.35, 0.46] | 1.00 |

As multipliers on expected tickets (posterior mean, 89% ETI):

| Effect | M2 (reported) | M1 (day of week + release only) |
|---|---|---|
| Release day vs no release | **3.10× [2.54, 3.74]** | 2.92× [2.38, 3.57] |
| Day after a release | **1.41× [1.13, 1.72]** | — |
| Weekend vs weekday | 0.56× [0.48, 0.64] | — |
| Growth over the 6-month window | 1.19× [0.95, 1.47] | — |
| Baseline (average non-release day) | 8.9 [8.3, 9.5] tickets | 9.2 [8.6, 9.9] tickets |
| NB `nb_alpha` (Poisson = ∞) | 6.3 [4.7, 8.2] | 5.9 [4.4, 7.7] |

**Substantive interpretation.**
- **Releases are the dominant driver.** All 4,000 posterior draws put the release multiplier above 2×, and 96% put it above 2.5×. A weekday that would see ~11 tickets sees ~34–40 on a release day.
- **Some of the load carries into the next day:** +41%, with a 99.6% posterior probability that the spillover is positive.
- **Weekends run at a bit over half the weekday volume.**
- **Volume may be growing.** There is an 88% probability of upward drift (~19% over six months), but a flat trend is not ruled out.
- **The release estimate barely moves between M1 and M2** (2.9× vs 3.1×).
- **The count stays overdispersed even after all this** (`nb_alpha` ≈ 6): a day expected to have 11 tickets has an 89% predictive range of roughly 3–21.
- **Individual weekdays cannot be ranked reliably.** Monday is the quietest weekday in 51% of draws, and Wednesday's lead over Tuesday depends on one day (2026-07-08; see below).

### Spike risk by scenario (current volume level)

Predictions use the trend at the last observed day, which adds a factor of 1.086 [0.97, 1.21] over the window average (`scenario_predictions.csv`, `scenario_expected_tickets.png`). P(≥40) averages exact negative-binomial tail probabilities over posterior draws (the posterior mean, never the median). A Monte Carlo check from the predictive draws agrees within 0.013.

| Day | Expected (no release) | P(≥40), no release | Expected (release) | 89% predicted count, release | P(≥40), release |
|---|---|---|---|---|---|
| Mon | 10.3 [8.5, 12.5] | 0.03% | 32.0 [23.9, 41.6] | 12–62 | 27% ⚠ |
| Tue | 12.2 [9.9, 14.6] | 0.12% | 37.5 [29.2, 47.6] | 15–69 | 39% |
| Wed | 13.0 [10.7, 15.6] | 0.21% | 40.2 [30.9, 51.2] | 16–74 | 45% † |
| Thu | 11.0 [9.0, 13.3] | 0.05% | 34.1 [26.3, 43.0] | 13–63 | 31% |
| Fri | 10.9 [8.9, 13.2] | 0.05% | 33.9 [25.8, 43.4] | 13–63 | 31% |
| Sat | 6.6 [5.3, 8.1] | ~0% | 20.5 [15.2, 26.8] | 8–40 | 5% ⚠ |
| Sun | 6.1 [4.9, 7.4] | ~0% | 18.9 [14.0, 24.9] | 7–36 | 3% ⚠ |

⚠ Extrapolation. There was 1 Monday release and **no weekend releases**, so these rows rely on the assumption that a release multiplies every day's baseline by the same factor.

† Wednesday ranks highest only because of 2026-07-08. Re-weighting the fit to leave that day out (PSIS-LOO) gives Wednesday release 40% vs Tuesday 42%, and P(Wednesday busier than Tuesday) falls from 0.70 to 0.42 (`extra_checks.json`).

### Which observed spikes are explained?

| Date | Day | Release? | Tickets | Expected (89% ETI) | LOO-PIT |
|---|---|---|---|---|---|
| 2026-05-14 | Thu | yes | 45 | 29.4 [23.3, 36.5] | 0.89 |
| 2026-06-24 | Wed | yes | 44 | 36.0 [28.6, 44.6] | 0.75 |
| **2026-07-08** | **Wed** | **no** | **42** | **11.8 [10.0, 13.8]** | **0.9996** |
| 2026-07-09 | Thu | yes | 53 | 30.9 [24.8, 38.1] | 0.95 |
| 2026-08-18 | Tue | yes | 42 | 35.3 [28.4, 43.5] | 0.72 |
| 2026-09-01 | Tue | yes | 48 | 35.7 [28.7, 44.1] | 0.83 |

The five release-day spikes are ordinary draws from a release-day distribution (LOO-PIT 0.72–0.95). **2026-07-08 is not.** With that day left out, the model expects 10.6 tickets, puts the chance of 40+ at 0.016%, and the chance of 42+ at about 1 in 12,000 (exact NB tails with PSIS-LOO weights; Pareto k = 0.46). Under a calibrated model, a day that extreme turns up somewhere in 180 days only ~1.5% of the time. So it most likely had a cause these predictors don't record. Treat it as a lead to check (outage, billing run, marketing email) rather than proof of a specific cause.

## Posterior Predictive Check

![Posterior predictive](posterior_predictive.png)

The posterior predictive distribution shows what the fitted model implies the data should look like. A well-fitting model produces replicated samples that closely overlap the observed data across the full range. Systematic discrepancies — the model under-predicts the tails, misses a mode, or over-disperses — indicate model misspecification and should be addressed before drawing conclusions.

Targeted test statistics (`criticism.json`; p = P(T_rep ≥ T_obs), with mid-p for ties):

| Statistic | Observed | Poisson (M0): 89% rep. / p | NegBin (M1): 89% rep. / p | NegBin ext (M2): 89% rep. / p |
|---|---|---|---|---|
| Variance / mean | 7.6 | [4.4, 6.5] / **0.003** | [5.5, 12.7] / 0.59 | [5.7, 12.5] / 0.62 |
| Max | 53 | [38, 52] / **0.04** | [45, 96] / 0.79 | [46, 94] / 0.80 |
| Days ≥ 40 | 6 | [0, 5] / **0.025** | [1, 9] / 0.29 | [2, 9] / 0.31 |
| Days ≥ 30 | 10 | [7, 14] / 0.65 | [5, 14] / 0.44 | [6, 14] / 0.49 |
| Zero days | 1 | [0, 1] / 0.09 | [0, 3] / 0.50 | [0, 3] / 0.50 |
| Weekend mean | 5.8 | [5.1, 6.7] / 0.56 | [4.9, 7.2] / 0.59 | [4.9, 7.1] / 0.58 |

**Assessment:** The negative-binomial models reproduce the overall shape, the count frequencies (`ppc_rootogram.png`), the spread, the maximum and the number of spike days. **The Poisson model cannot.** It under-predicts the variance (observed 7.6 is above its entire 89% replicate range) and the number of 40+ days. This confirms the overdispersion you suspected. M2 shows no systematic miss:
- no leftover spillover or time pattern in its residuals (`residuals.png`: day-after-release mean residual 0.07 ± 0.24; time Spearman ρ = 0.02)
- no serial correlation (lag-1 ACF 0.01, lag-7 −0.11, both inside the ±0.15 band).

## Calibration

![PIT ECDF](pit_ecdf.png)

The PIT-ECDF plot tests whether the model's predictive distribution is calibrated. It shows the ECDF of the PIT values minus the uniform CDF (ΔECDF); a calibrated model stays near zero, and the annotation gives the `pot_c` p-value. Above zero then below means intervals that are too narrow (over-confident); below then above means too wide (under-confident); a one-sided bulge means location bias. Say whether these are LOO-PIT or in-sample PPC-PIT values (`pit_method` in `calibration.json`); for discrete outcomes, note that the PIT is randomized.

![Coverage](pit_coverage.png)

The coverage plot asks the same question in coverage units: do nominal central predictive intervals (50%, 80%, 95%) contain that fraction of the observations? Above zero, intervals cover more than nominal (under-confident); below zero, less (over-confident).

**Assessment:** Calibration is excellent: well-calibrated.
- These are **LOO-PIT** values, randomized because counts are discrete.
- The `pot_c` test gives p = 0.49 on the raw PIT and p = 0.44 on central coverage (α = 0.01), with mean coverage deviation +0.012. LOO is reliable here (max Pareto k = 0.46).
- **The Poisson model fails both tests decisively** (p = 2×10⁻¹¹ and 6×10⁻¹⁷; mean coverage deviation −0.15, **over-confident**; `poisson/pit_ecdf.png`). Its release interval (2.62–3.12×) is less than half the width of the NB one (2.54–3.74×).
- A passed test means no departure was detected at this level. It does not establish calibration within each weekday, or on future data.

## Model Comparison

| Model | ELPD (LOO) | SE | ΔELPD | dSE | p_worse | Weight |
|-------|------|----|-------|-----|---------|--------|
| `negbin_ext` (M2) | −548.2 | 12.5 | 0 | — | — | 0.74 |
| `negbin` (M1) | −550.6 | 11.8 | −2.3 | 3.2 | 0.76 | 0.23 |
| `poisson` (M0) | −629.4 | 32.2 | −81.1 | 21.3 | ≈1.00 | 0.03 |

![Model comparison](model_comparison.png)

**Assessment:**
- **Negative binomial beats Poisson decisively:** ΔELPD = 81, dSE = 21. Poisson's p_loo of 24 for 8 parameters and its Pareto k > 0.7 also point to a misspecified likelihood.
- **LOO cannot separate M1 and M2.** ΔELPD = 2.3 ± 3.2, which ArviZ flags as below 4.
- **M2 is reported because M1 under-predicts the day after a release:** M1's quantile residuals on those days average +0.61 (SE 0.24), about 2.5 SE above zero, and M2 removes this.
- **This departs from the plan.** `plan.md` required both residual and LOO support for M2's terms. LOO supports neither term, and the residuals do not support the trend (M1 time ρ = 0.09, p = 0.25). Keeping the trend therefore departs from the plan; it is reported with its full uncertainty.
- **The headline barely moves:** the release effect is 2.92× in M1 and 3.10× in M2.

## Prior Sensitivity

![Prior sensitivity](psense.png)

| Parameter | Prior CJS | Likelihood CJS | Diagnostic |
|-----------|-----------|----------------|------------|
| `beta_release` | 0.016 | 0.094 | Low prior sensitivity; likelihood-driven ✓ |
| `beta_post_release` | 0.024 | 0.100 | Low prior sensitivity; likelihood-driven ✓ |
| `beta_trend` | 0.008 | 0.087 | Low prior sensitivity; likelihood-driven ✓ |
| `overdispersion` | 0.007 | 0.157 | Low prior sensitivity; likelihood-driven ✓ |
| `intercept` | 0.018 | 0.097 | Low prior sensitivity; likelihood-driven ✓ |
| `dow_effect[·]` (max over days) | 0.032 (Sun) | 0.076–0.095 | Low prior sensitivity; likelihood-driven ✓ |

**Assessment:** Prior sensitivity is low; nothing is flagged. Every prior CJS is ≤ 0.032, against a 0.05 flag. The likelihood CJS values (0.08–0.16) show the data are doing the work. The conclusions do not depend on prior choices, including the Exponential(1) shrinkage toward Poisson. M1 gives the same picture (max prior CJS 0.035; `negbin/psense.json`).

## Limitations and Threats

1. **Synthetic data.** Every estimate comes from a simulation whose structure the analyst knew. Real data may have holidays, multiple products, seasonality or outages. *Resolve:* rerun the scripts on the real `tickets.csv`. The pipeline needs only `date`, `day_of_week`, `release` and `tickets`.
2. **Association, not causation.** Releases are scheduled, and the model averages over releases of very different size. The direction of any bias depends on how releases are scheduled:
   - if they coincide with other ticket drivers (onboarding waves, marketing sends, quarter-end), 3.1× overstates the release itself;
   - if they are deliberately placed on quiet days, it understates it.
   *Resolve:* add release metadata (size, major vs hotfix) as release-level effects. For a causal answer, use interrupted time series or difference-in-differences around the staggered release dates.
3. **Unrecorded incidents.** 2026-07-08 is unexplained by the predictors. Days like it inflate the NB dispersion, which makes predictive intervals on normal days somewhat **too wide**, and smaller incidents are indistinguishable from noise. *Resolve:* join an incident/outage log as a predictor.
4. **Unreliable weekday ranking.** Monday is the quietest weekday in 51% of draws (in the simulator it is actually the busiest), and Wednesday's top rank rests on one day. Parameter recovery missed both Monday and Wednesday. *Resolve:* more history before acting on weekday-to-weekday differences. Only the weekend dip is solid.
5. **Same release multiplier on every weekday.** No release × day-of-week interaction was fitted (16 releases cannot support one), so the Monday and weekend release rows are extrapolations. *Resolve:* more releases, or a hierarchical release-by-weekday effect.
6. **Linear trend, weakly identified.** Growth is 0.95–1.47× over the window, and "current level" predictions inherit this uncertainty (factor 0.97–1.21). Do not extrapolate the trend weeks ahead. *Resolve:* a longer history, or active customers as an exposure.

## Suggested Next Steps

1. **Check 2026-07-08** against incident, status-page and billing logs. If a cause turns up, add it as a predictor and refit; `nb_alpha` should rise (less unexplained scatter).
2. **Staff to the release calendar.** This forecast needs only the calendar, not causation. On a Tue–Fri release day, expect roughly 3× normal volume: the 89% predictive range runs from about 13–63 (Thu/Fri) to 15–74 (Tue/Wed), and P(≥40) is about 30–45%. Expect about 1.4× the next day. The weekday differences are too uncertain to pick a "quieter" release day. The data also contain no weekend releases and one Monday release, so they cannot test moving releases.
3. **Collect release metadata** (size, type) to learn which releases drive spikes, through release-level (hierarchical) effects.
4. **Validate forward in time.** Refit on the first ~5 months and score the last 4 weeks; LOO is in-sample by design and says nothing about drift.
5. **No sampler or prior changes are needed.** The harness (`check_report.json`) reports all diagnostics within bounds: proceed to interpretation.

## Appendix

**Full summary (M2, `summary.csv`; 89% ETI):**

| | mean | sd | eti89_lb | eti89_ub | ess_bulk | ess_tail | r_hat |
|---|---|---|---|---|---|---|---|
| intercept | 2.182 | 0.043 | 2.113 | 2.251 | 4803 | 3390 | 1.000 |
| dow_effect[Mon] | 0.065 | 0.092 | −0.082 | 0.214 | 5223 | 2981 | 1.001 |
| dow_effect[Tue] | 0.228 | 0.091 | 0.087 | 0.374 | 5352 | 3451 | 1.000 |
| dow_effect[Wed] | 0.296 | 0.088 | 0.158 | 0.436 | 5173 | 3397 | 1.003 |
| dow_effect[Thu] | 0.131 | 0.090 | −0.010 | 0.274 | 6300 | 3230 | 1.000 |
| dow_effect[Fri] | 0.123 | 0.091 | −0.020 | 0.270 | 6213 | 3047 | 1.000 |
| dow_effect[Sat] | −0.380 | 0.103 | −0.539 | −0.214 | 5838 | 3087 | 1.000 |
| dow_effect[Sun] | −0.463 | 0.107 | −0.633 | −0.299 | 5018 | 3466 | 1.001 |
| beta_release | 1.123 | 0.121 | 0.932 | 1.320 | 4723 | 3152 | 1.001 |
| beta_post_release | 0.338 | 0.130 | 0.123 | 0.541 | 5083 | 3320 | 1.001 |
| beta_trend | 0.047 | 0.040 | −0.016 | 0.111 | 5833 | 2993 | 1.001 |
| overdispersion | 0.403 | 0.035 | 0.349 | 0.463 | 4980 | 3007 | 1.001 |

**Seeds.**
- Data: 3088 (`"support-tickets-synthetic-data"`).
- Prior predictive: 3318.
- Fits: Poisson 2637, NegBin 2485, NegBin ext 2917 (`"support-tickets-<kind>-v1"`).
- Criticism and scenarios: both 2613. The character sums of `"support-tickets-criticism"` and `"support-tickets-scenarios"` happen to coincide; this is harmless because they drive separate random streams.
- Calibration script: default seed 214.

**Run order.**
1. `01_simulate_and_explore.py`
2. `02_prior_predictive.py`
3. `03_fit_models.py`
4. The skill's `diagnose_model.py` and `calibration_check.py --var-name tickets`, per model
5. `04_criticize_and_compare.py`
6. `05_interpret.py`
7. `check_diagnostics.py` (with `--psense`)
8. `06_finalize.py`
9. `07_extra_checks.py`

Tests: `pytest tests/` (22 tests).

**Software:** Python 3.12.12, PyMC 6.3.2, nutpie 0.16.11, ArviZ 1.3.0 (arviz-stats 1.3.3, arviz-plots 1.3.2), NumPy 2.5.4, pandas 3.1.0, xarray 2026.9.0, SciPy 1.18.1. On PyMC 6.3.2, `nuts_sampler_kwargs={"low_rank_modified_mass_matrix": True}` raises a FutureWarning recommending `nuts={"adaptation": "low_rank"}`, but still applies.

**Synthetic-truth checks** (possible only because the data are simulated):
- **Parameter recovery:** 10 of 12 true values fall inside M2's 89% ETIs (83%, against a nominal 89%), including:
  - release: true 3.5×, estimated 3.1× [2.5, 3.7]
  - spillover: true 1.5×, estimated 1.41×
  - trend: true 1.25×, estimated 1.19×
  - overdispersion
  The misses are `dow_effect[Mon]` and `dow_effect[Wed]`.
  - Monday: this dataset's Mondays without a release or post-release are a 0.3rd-percentile draw across 300 simulator seeds, while the simulator's long-run weekday means match the truth (`extra_checks.json`). That is sampling noise, not a coding error.
  - Wednesday: pulled up by the 2026-07-08 incident.
- **Hidden incidents:** 2026-07-08 (42 tickets) is the day the analysis flags. The other planted incident (Fri 2026-09-25: 17 tickets vs ~11 expected) cannot be told apart from noise.

**Red-team checks set in `plan.md`, with outcomes:**
1. **Weekday alignment.** The unit test passes. The plan's bar ("Monday ranks highest") was not met because of the unlucky Mondays. Revised criterion: a shifted mapping would move the weekend dip, but Sat and Sun are the two most negative effects and both true values are inside their ETIs. Passed on that revised, disclosed criterion.
2. **Spillover / time features.** Hand-built calendar tests pass.
3. **`pm.set_data` scenarios.** Re-predicting the observed design reproduces the in-sample `mu` exactly and the ticket means within Monte Carlo error (max |z| = 2.7). That check cannot detect a `set_data` call that silently fails to apply, so scenario `mu` was also recomputed by hand from the parameter draws: max relative error 3e-15.
4. **Overstated claims.** An independent adversarial reviewer found no code bugs. Its corrections were adopted, after verification in `07_extra_checks.py`:
   - causal wording in the lead sentence
   - 07-08 tail probability (originally 1 in 2,500 / 7%, now 1 in 12,000 / 1.5%)
   - Wednesday ranking resting on 07-08
   - the honest account of why M2 was chosen
   - disclosure that the analyst knew the simulator's structure
