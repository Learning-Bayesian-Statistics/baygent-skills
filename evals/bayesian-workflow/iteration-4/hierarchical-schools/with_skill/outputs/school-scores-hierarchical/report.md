<!-- Saved by the eval orchestrator from the agent's final message: this harness blocks subagents from writing report files. -->
# School Test Scores: Between- vs Within-School Variation — Bayesian Analysis Report

## Executive Summary

No data were supplied, so these numbers come from a **simulated dataset with your design** (200 students, 15 schools, three with only 5 students; true between-school share 0.20) to demonstrate the analysis. To run it on your own scores, supply a CSV with columns `school`, `student_id`, `score` in place of `data/school_scores.csv` and run `run_all.sh`. In this simulated district about **23% of score variance lies between schools** (ICC posterior mean 0.23, 89% ETI 0.10 to 0.38); the other ~77% is variation among students in the same school. School means vary with an SD of about **6.2 points** (89% ETI 3.9 to 8.9) around an average-school mean of 66.1, against a within-school student SD of **11.4 points** (89% ETI 10.5 to 12.4). The hierarchical model gives each school an estimate that accounts for its size: the 5-student schools are pulled about 43% of the way toward the average school, the 30-student school about 12%. Main caveats: with only 15 schools the between-school share is imprecise (about a 1-in-5 chance it exceeds 0.30) and mildly sensitive to the prior; most small schools' ranks are uncertain across a 9-to-10-place span (89% ETI).

## Data and Question

| | |
|---|---|
| Source | Synthetic: `make_data.py` (seed 2592), varying-intercept Normal model with true average-school mean 62, between-school SD 5, within-school SD 10 (true ICC 0.20). No real data were provided. |
| Sample size | N = 200 students in J = 15 schools |
| Key variables | `school` (S01–S15, grouping factor); `student_id`; `score` (IRT-type scale score, typical student ≈ 60, no hard floor or ceiling) |
| Question | What share of score variance is between vs within schools, and what is each school's mean once its sample size is accounted for? |

School sizes: 5, 5, 5, 6, 7, 8, 10, 12, 13, 15, 17, 20, 22, 25, 30. Overall (student-weighted) mean 64.6, SD 12.6, range 29.9 to 103.7; no missing values. A first simulator draft used a 0–100 percent-correct scale and produced a score above 100, so the outcome was defined as an unbounded scale score and the generating values were lowered before any model was fitted. This seed's dataset is atypical in two ways. Its pooled within-school SD (11.3) exceeds that of 99.4% of 1,000 datasets from the same generator. And student sampling noise pushed the raw school means up by 3.0 points on average (combined z = 3.07, one-sided p ≈ 0.001; school S12 alone is a 3.2-SD draw). In this draw, smaller schools also happen to have higher raw means (r = −0.57 between school size and raw mean).

## Model Specification

![Model graph](model_graph.png)

The model graph shows the directed structure of the generative process. Plates indicate replicated structure (e.g., over observations or groups). Shaded nodes are observed; unshaded nodes are latent parameters or hyperparameters with priors.

**Generative story.** Each school's underlying mean θ_j is drawn from a Normal population of school means with centre μ (the average school, unweighted by size) and SD σ_school. Each student's score is drawn around their school's mean with SD σ_student. The between-school share of variance is ICC = σ_school² / (σ_school² + σ_student²). In code: score_i ~ Normal(θ_school[i], σ_student); θ_j = μ + σ_school · z_j, z_j ~ Normal(0, 1). This is the non-centered form, chosen because several schools have only 5–8 students.

| Parameter | Prior | Justification |
|-----------|-------|---------------|
| μ (average-school mean) | Normal(60, 15) | The scale is built so a typical student scores ~60; 94% ETI [32, 88] covers any plausible average while ruling out negative or >120 means. |
| σ_school (between-school SD) | Gamma(2, 0.3) | Mean 6.7, 94% ETI [0.9, 17.9] points. An SD above ~18 (schools routinely 35+ points apart) is implausible. Shape 2 gives zero density at 0 rising linearly (boundary-avoiding): it down-weights, but does not exclude, near-zero values and removes the funnel neck. |
| z_j | Normal(0, 1) | Non-centered parameterization of θ_j ~ Normal(μ, σ_school). |
| σ_student (within-school SD) | Gamma(3, 0.2) | Mean 15, 94% ETI [3.3, 35] points; 200 students identify it tightly. |
| ICC (derived) | implied: median 0.15, 94% ETI [0.003, 0.85] | Not a separate prior; the priors above leave the quantity of interest broadly open. |

## Prior Predictive Check

![Prior predictive](prior_predictive.png)

The prior predictive distribution shows the data the model would generate before seeing any observations, using only the priors. Plausible Bayesian models produce prior predictive samples that span — but do not wildly exceed — the range of the observed data. Tightly bunched priors that exclude the observed range indicate priors that are too narrow; priors that produce wildly implausible values (e.g., negative blood pressure, billion-dollar daily revenue) indicate priors that are too wide and should be tightened before sampling.

**Assessment:** Across 1,000 prior draws, simulated scores centre on 60, and the 98% central ETI is [−0.3, 120.6]. Only 2.1% fall outside the plausible range [0, 120], well under the 10% bar. The implied SD of school means has a 94% ETI of 2.6 to 18.3 points, containing the observed 6.8. The priors are neither over-tight nor over-wide, and none were revised (`prior_checks.json`).

## Sampling and Convergence

| Diagnostic | Value | Threshold | Status |
|------------|-------|-----------|--------|
| Max R-hat | 1.001 | ≤ 1.01 | ✓ |
| Min ESS (bulk) | 2714 | ≥ 100 × n_chains (400) | ✓ |
| Min ESS (tail) | 2775 | ≥ 100 × n_chains (400) | ✓ |
| Divergences | 0 | 0 (or near zero) | ✓ |

nutpie with low-rank mass-matrix adaptation, 4 chains × 2,000 draws (1,000 tuning). Tree-depth saturation 0%; E-BFMI fine for all chains. Posterior correlations among μ, σ_school and σ_student are all |r| ≤ 0.13 (`pair.png`).

![Trace](trace.png)
![Rank](rank.png)

Rank-vline trace plots check chain mixing. Well-mixed chains show overlapping rank distributions across chains — the vertical lines (one per chain) sit close to the uniform expectation. Visible separation between chains, monotone drift, or stuck chains indicate non-convergence and the posterior should not be interpreted.

**Assessment:** `check_diagnostics.py` rates convergence **excellent**: all convergence diagnostics passed (R-hat ≤ 1.01, ESS adequate, no divergences), with no problematic parameters. The trace and rank plots show four overlapping, stationary chains.

## Posterior

![Forest](forest.png)

The forest plot shows posterior medians (points) and credible intervals (lines) for the parameters of interest. Wide intervals indicate parameters the data are only weakly informative for; narrow intervals concentrated away from zero indicate strong evidence in a direction.

| Parameter | Mean | SD | 89% ETI | P(>0) |
|-----------|------|----|---------|-------|
| μ (average-school mean) | 66.1 | 1.9 | [63.2, 69.2] | 1.00 |
| σ_school (between-school SD) | 6.16 | 1.60 | [3.93, 8.90] | 1.00 |
| σ_student (within-school SD) | 11.40 | 0.60 | [10.47, 12.40] | 1.00 |
| ICC (between-school share) | 0.228 | 0.089 | [0.104, 0.385] | 1.00 |

P(>0) is 1 by construction for these positive quantities. The informative probabilities are for the ICC: P(ICC > 0.05) = 0.999, P(ICC > 0.10) = 0.95, P(ICC > 0.30) = 0.20, P(ICC > 0.50) = 0.006. The SD of the 15 realised school means (finite-population SD for these schools) is 5.8 points (89% ETI 4.2 to 7.3). The mean of a new school from the same population has an 89% posterior predictive ETI of 55.8 to 76.6. Note: μ is the centre of the school-mean population, unweighted by school size (66.1). The student-weighted mean score is 64.6; they differ because larger schools score lower in this draw.

![ICC posterior](icc_posterior.png)

**Substantive interpretation.** School membership matters, but most variation is among students. There is about a 95% probability that schools account for more than a tenth of score variance, and about an 80% probability that they account for less than 30%. A school one between-school SD above average scores about 6 points higher, roughly half of one within-school student SD (11.4). So two students in the same school typically differ more than two school averages do. With only 15 schools, anything from about 0.10 to 0.38 is consistent with the data.

### School-level estimates (accounting for sample size)

![Shrinkage](shrinkage.png)

Grey: each school analysed alone (no pooling). Blue: hierarchical (partial pooling). Each estimate is a precision-weighted blend of the school's own mean and μ, so small, noisy schools lean more on μ. The 5-student schools put a posterior-mean weight of 0.43 on μ, the 30-student school 0.12. 89% ETIs are about 15% narrower than no-pooling for the 5-student schools and 3% narrower for the largest.

| School | n | Raw mean | Hierarchical mean | 89% ETI | Weight on μ | P(θ_j > μ) | Rank (1 = top): median [89% ETI] |
|---|---|---|---|---|---|---|---|
| S13 | 20 | 55.4 | 57.2 | [53.2, 61.1] | 0.17 | 0.001 | 15 [12, 15] |
| S08 | 10 | 56.9 | 59.4 | [54.4, 64.4] | 0.28 | 0.03 | 14 [10, 15] |
| S05 | 30 | 59.6 | 60.3 | [57.2, 63.4] | 0.12 | 0.01 | 13 [10, 15] |
| S11 | 17 | 60.5 | 61.6 | [57.5, 65.5] | 0.19 | 0.06 | 12 [9, 14] |
| S09 | 25 | 61.0 | 61.6 | [58.3, 65.0] | 0.14 | 0.05 | 12 [9, 14] |
| S01 | 12 | 65.2 | 65.4 | [60.7, 70.0] | 0.24 | 0.42 | 9 [5, 12] |
| S04 | 8 | 66.8 | 66.5 | [61.1, 72.0] | 0.32 | 0.56 | 8 [3, 12] |
| S15 | 13 | 67.6 | 67.3 | [62.9, 71.7] | 0.23 | 0.66 | 7 [3, 11] |
| S10 | 6 | 68.6 | 67.6 | [61.9, 73.4] | 0.38 | 0.66 | 7 [2, 11] |
| S02 | 5 | 69.7 | 68.2 | [61.8, 74.6] | 0.43 | 0.69 | 6.5 [2, 11] |
| S07 | 15 | 71.5 | 70.3 | [66.0, 74.7] | 0.21 | 0.92 | 4 [1, 8] |
| S06 | 5 | 75.3 | 71.3 | [65.0, 78.0] | 0.43 | 0.90 | 3 [1, 9] |
| S03 | 22 | 72.4 | 71.4 | [67.6, 75.2] | 0.15 | 0.97 | 3 [1, 7] |
| S12 | 5 | 75.7 | 71.6 | [64.8, 78.4] | 0.43 | 0.91 | 3 [1, 9] |
| S14 | 7 | 75.0 | 71.9 | [66.1, 77.8] | 0.35 | 0.93 | 3 [1, 8] |

The full table, with no-pooling intervals and the synthetic true means, is in `school_estimates.csv`. The three highest raw means (S12, S06, S14; 5, 5 and 7 students) drop 3–4 points, because part of their apparent lead is luck. S13 is confidently in the bottom three (P(rank ≥ 13) = 0.93; P(rank = 15) = 0.61), and no school is confidently first. Among the 10 schools with P(θ_j > μ) above 0.9 or below 0.1, the model expects about 0.5 wrong-side calls in total (P(at least one) ≈ 0.42).

## Posterior Predictive Check

![Posterior predictive](posterior_predictive.png)

The posterior predictive distribution shows what the fitted model implies the data should look like. A well-fitting model produces replicated samples that closely overlap the observed data across the full range. Systematic discrepancies — the model under-predicts the tails, misses a mode, or over-disperses — indicate model misspecification and should be addressed before drawing conclusions.

**Assessment:** Replicated distributions overlap the observed scores across their range, with no missed tail or mode. Targeted test statistics all sit in the bulk: P(T_rep ≥ T_obs) is 0.49 for the mean, 0.53 for the SD, 0.56 for the minimum, 0.19 for the maximum and 0.51 for skewness. The statistic behind the ICC, the **SD of the 15 school means**, is 6.78 observed against a posterior predictive 89% ETI of [4.91, 8.92] (p = 0.52; `ppc_sd_school_means.png`).

Per school (`ppc_per_school.png`), every school mean is reproduced (p 0.26–0.70). Three of 15 school SDs fall outside their 5–95% predictive band: S02 (n = 5, SD 4.1), S06 (n = 5, SD 18.4) and S11 (n = 17, SD 6.9). About 1.5 are expected by chance and 3 or more happen about 18% of the time, so this is consistent with a common within-school SD. With real data, this is the first place to look for misfit.

## Calibration

![PIT ECDF](pit_ecdf.png)

The PIT-ECDF plot tests whether the model's predictive distribution is calibrated. It shows the ECDF of the PIT values minus the uniform CDF (ΔECDF); a calibrated model stays near zero, and the annotation gives the `pot_c` p-value. Above zero then below means intervals that are too narrow (over-confident); below then above means too wide (under-confident); a one-sided bulge means location bias. Say whether these are LOO-PIT or in-sample PPC-PIT values (`pit_method` in `calibration.json`); for discrete outcomes, note that the PIT is randomized.

![Coverage](pit_coverage.png)

The coverage plot asks the same question in coverage units: do nominal central predictive intervals (50%, 80%, 95%) contain that fraction of the observations? Above zero, intervals cover more than nominal (under-confident); below zero, less (over-confident).

**Assessment:** These are **LOO-PIT** values (`pit_method: loo_pit`; max Pareto k 0.38). `check_diagnostics.py` rates calibration **excellent**, well-calibrated. The `pot_c` uniformity test passes for the PIT (p = 0.49) and for central coverage (p = 0.45) at α = 0.01, with mean coverage deviation 0.009. The test detected no departure; it does not establish calibration within each school.

## Model Comparison

| Model | ELPD | SE | ΔELPD | Weight |
|-------|------|----|-------|--------|
| Partial pooling (main) | −776.6 | 10.7 | 0 | 1.00 |
| No pooling | −777.8 | 10.6 | −1.2 (dse 1.6, p_worse 0.78) | 0.00 |
| Complete pooling | −792.8 | 10.9 | −16.2 (dse 4.9, p_worse 1.00) | 0.00 |

**Assessment:** Ignoring schools is clearly worse at predicting held-out students (ΔELPD −16.2 ± 4.9), which is consistent with real between-school variation. Partial and no pooling cannot be separated by LOO (−1.2 ± 1.6; ArviZ flags |elpd_diff| < 4, so p_worse is unreliable). That is expected, because leave-one-student-out asks about new students in schools already observed. The stacking weights are unstable for this pair: an earlier Monte Carlo-equivalent run gave 0.93 / 0.07. Partial pooling is preferred on design grounds instead: it is better founded and narrower for the small schools, and closer to the truth on synthetic data (Appendix). All Pareto k ≤ 0.52.

## Prior Sensitivity

![Prior sensitivity](psense.png)

Power-scaling of the top-level priors (μ, σ_school, σ_student), per the skill's hierarchical guidance:

| Parameter | Prior CJS | Likelihood CJS | Diagnostic |
|-----------|-----------|----------------|------------|
| μ | 0.021 | 0.051 | Low prior sensitivity ✓ |
| σ_school | 0.056 | 0.099 | Borderline "potential prior-data conflict" flag: both CJS just above 0.05; with 15 schools both prior and data inform σ_school |
| σ_student | 0.002 | 0.204 | Likelihood-driven ✓ |
| ICC | 0.057 | 0.132 | Same borderline flag as σ_school |

**Assessment:** `check_diagnostics.py` rates prior sensitivity **moderate** (max prior CJS 0.057, under its 0.10 flag). Its next-step line leaves the parameter name blank because none crosses 0.10; the two at the margin are σ_school and the ICC. As an alternative prior family, a HalfNormal(10) on σ_school (mode at zero, so no boundary avoidance) changed the headline estimates little: ICC 0.235 (89% ETI 0.106 to 0.401) against 0.228 (0.104 to 0.385), P(ICC > 0.30) 0.22 against 0.20, and school means moved by at most 0.09 points. Only this one alternative was tried; a prior concentrated near zero was not. Power-scaling all priors, including z_j ~ Normal(0, 1), gives prior CJS of 0.28 for σ_school and 0.29 for the ICC (`psense_all_priors_incl_z_school.json`). That is mechanical in the non-centered form: scaling z's prior by α rescales the population SD to σ_school/√α, which σ_school absorbs. It measures sensitivity to the hierarchical structure, not to a hyperprior.

## Limitations and Threats

This section is mandatory. Rank threats by severity. For each: state the assumption that might be violated, the direction of bias if violated, and what additional data or design would resolve the threat.

1. **Synthetic, atypical data.**
   - *Assumption:* the numbers describe a real district. They do not.
   - *What happened:* this draw has an unusually large within-school SD and upward student-sampling noise in the school means, so the 89% ETIs for μ ([63.2, 69.2], truth 62) and σ_student ([10.5, 12.4], truth 10) miss their generating values while tracking the data.
   - *Evidence the model is fine:* across 50 new datasets at the same truth, the posterior means average 61.7 / 5.01 / 9.98 / 0.209 and 89% coverage is 0.82–0.92.
   - *Resolution:* run on real data.
2. **Only 15 schools.**
   - *Assumption:* 15 groups pin down a variance component. They only partly do: the ICC 89% ETI is 0.10 to 0.38, with a borderline prior flag.
   - *Direction of bias:* if true school differences were near zero, the Gamma(2, ·) prior would overstate the ICC somewhat.
   - *Resolution:* more schools, not more students per school.
3. **Descriptive, not value-added or causal.**
   - *Assumption:* school differences reflect schools. In reality they mix school practice with intake (prior attainment, socio-economic status).
   - *Direction of bias:* schools with advantaged intake look better.
   - *Resolution:* add student prior attainment and intake covariates; causal claims need a design addressing selection.
4. **Exchangeability of schools.**
   - *Assumption:* school effects do not depend on school size. In this draw, size and raw mean correlate at r = −0.57.
   - *Direction of bias:* if size really tracks performance, small schools are shrunk toward the wrong centre, which over-shrinks small high-scorers or small low-scorers.
   - *Resolution:* add log(n_j) or other school-level predictors of θ_j.
5. **One within-school SD for all schools.**
   - *Assumption:* students are equally spread in every school. Three of 15 SDs sit at the edge of their bands here, which is chance-consistent.
   - *Direction of bias:* small-school intervals come out too narrow for heterogeneous schools and too wide for homogeneous ones.
   - *Resolution:* a hierarchical log σ_j, compared by LOO and PPC.
6. **Small-school estimates can still be wrong.**
   - *Assumption:* posterior probabilities for small schools are well calibrated. They are, but a single school can still be a bad draw.
   - *Example:* S12 (n = 5) has P(θ_j > μ) = 0.91, yet its true mean (61.3) is below the true μ (62), because its raw mean is a 3.2-SD sampling draw.
   - *Direction of bias:* lucky small schools look better than they are, unlucky ones worse.
   - *Resolution:* report intervals and probabilities, not league tables.
7. **Normal likelihood, no ceiling, no classroom level.**
   - *Assumption:* scores are unbounded and students are exchangeable within a school.
   - *Direction of bias:* with a ceiling, top-school means and within-school SDs are underestimated; ignoring classrooms understates uncertainty in school means.
   - *Resolution:* `pm.Censored` for a percent-correct test, and a classroom level if available.

## Suggested Next Steps

`check_diagnostics.py` returned one step: "Moderate prior sensitivity on [σ_school, ICC]. Note in the report; conclusions for those parameters depend partly on the prior." The parameter names were filled in by hand because the harness left them blank. It is addressed above.

1. Run `run_all.sh` on the real CSV. Re-check the prior predictive range against the real test's scale, and keep the HalfNormal refit; consider adding a prior concentrated near zero as a second robustness check.
2. Add school size (log n_j) and intake covariates at the school level, and student prior attainment if the goal is to compare school effectiveness.
3. Fit a school-varying within-school SD and compare it with LOO and the per-school SD PPC.
4. For decisions about new or future schools, cross-validate by school (leave-one-school-out / K-fold by school) rather than by student.
5. If the real test is percent-correct with a ceiling, switch to a censored likelihood and recheck the PPC of the maximum.

## Appendix

**Posterior summary** (`summary.csv`, `azs.summary`, 89% ETI):

| Parameter | Mean | SD | 89% ETI | ESS bulk | ESS tail | R-hat | MCSE (mean) |
|---|---|---|---|---|---|---|---|
| mu | 66.08 | 1.91 | [63.16, 69.17] | 5441 | 4127 | 1.001 | 0.028 |
| sigma_school | 6.16 | 1.60 | [3.93, 8.90] | 2783 | 2923 | 1.001 | 0.033 |
| sigma_student | 11.40 | 0.61 | [10.47, 12.40] | 10266 | 5837 | 1.001 | 0.006 |
| icc | 0.228 | 0.089 | [0.104, 0.385] | 2714 | 2775 | 1.001 | 0.002 |
| theta[S01] | 65.36 | 2.88 | [60.75, 70.00] | 14497 | 6437 | 1.000 | 0.024 |
| theta[S02] | 68.17 | 4.04 | [61.79, 74.62] | 12376 | 6089 | 1.001 | 0.036 |
| theta[S03] | 71.41 | 2.35 | [67.62, 75.17] | 12130 | 6666 | 1.001 | 0.021 |
| theta[S04] | 66.54 | 3.37 | [61.13, 71.98] | 14563 | 6289 | 1.000 | 0.028 |
| theta[S05] | 60.34 | 1.95 | [57.20, 63.43] | 11864 | 6541 | 1.000 | 0.018 |
| theta[S06] | 71.35 | 4.12 | [64.95, 78.05] | 10085 | 5734 | 1.001 | 0.041 |
| theta[S07] | 70.33 | 2.71 | [66.03, 74.70] | 12874 | 6752 | 1.000 | 0.024 |
| theta[S08] | 59.43 | 3.14 | [54.42, 64.41] | 10778 | 5839 | 1.001 | 0.030 |
| theta[S09] | 61.64 | 2.12 | [58.27, 65.01] | 14502 | 6847 | 1.000 | 0.018 |
| theta[S10] | 67.58 | 3.65 | [61.87, 73.42] | 13050 | 5822 | 1.001 | 0.032 |
| theta[S11] | 61.55 | 2.52 | [57.52, 65.53] | 14535 | 6315 | 1.000 | 0.021 |
| theta[S12] | 71.64 | 4.24 | [64.79, 78.44] | 10657 | 5874 | 1.000 | 0.041 |
| theta[S13] | 57.18 | 2.45 | [53.22, 61.10] | 11626 | 6755 | 1.000 | 0.023 |
| theta[S14] | 71.88 | 3.70 | [66.13, 77.84] | 10837 | 6189 | 1.000 | 0.036 |
| theta[S15] | 67.31 | 2.79 | [62.86, 71.73] | 13984 | 6079 | 1.001 | 0.024 |

**Additional validation:**
- *Simulation-based calibration* (`sbc.py`, `sbc_results.json`): 100 prior-predictive datasets with the same design, each refit with 2 chains × 500 draws (500 tuning).
  - 89% ETI coverage: μ 0.88, σ_school 0.92, σ_student 0.93, ICC 0.91 (MC SE ±0.03). School means: 0.891 over 1,500 school-fits; these are not independent within a dataset, so the precision is optimistic.
  - Rank uniformity: KS p ≥ 0.27; χ² (10 bins) p ≥ 0.08.
  - Verdict: no evidence of miscalibration at the resolution 100 simulations allow (roughly ±0.06 in coverage). 5 of 100 fits had divergences (11 total).
- *Fixed-truth recovery* (`recovery_check.py`, `recovery_results.json`): 50 new datasets at the true values, 2 chains × 1,000 draws, 0 divergences.
  - Average posterior means: μ 61.7, σ_school 5.01, σ_student 9.98, ICC 0.209 (truth 62 / 5 / 10 / 0.20).
  - 89% ETI coverage: μ 0.92, σ_school 0.82, σ_student 0.86, ICC 0.82 (MC SE 0.044); school means 0.875.
- *Rao-Blackwell parity:* MCMC means of θ_j match the closed-form Normal-Normal conditional mean averaged over hyperparameter draws within 0.07 points. Max |z| is 2.9, using the MCSE of the per-draw difference, against a bar of 4. Permuting school labels (negative control) gives max |z| = 361, so the check catches label misalignment.
- *Recovery on the analysed dataset:* σ_school and ICC are covered; μ and σ_student are not (Limitation 1). 12 of 15 true school means fall inside their 89% ETIs; S04, S12 and S15 do not, and all three have raw means 6–14 points above truth. RMSE against the true school means: raw 5.5 vs hierarchical 4.2; for schools with ≤ 8 students, 7.7 vs 5.8. This is one dataset, so it illustrates the benefit rather than proving it.
- *Unit tests:* `test_school_utils.py`, 12 tests covering the design, simulator determinism and unbiasedness, label round-trip, ICC and shrinkage formulas, and xarray broadcasting.

**Reproducibility:**
- `run_all.sh` regenerates every artifact in a single pass, about 100 s.
- Seeds: data 2592, fits 2852 (child seed per model), post-processing 4118, SBC 1917, recovery 2484.
- Re-running reproduces the main posterior draws bit for bit (checked across separate processes and two full passes).
- One early run, before code was finalised, differed at Monte Carlo level only (μ mean 66.02 vs 66.08); the cause was not identified. All numbers here come from the final pass.

**Software:** PyMC 6.3.2, nutpie 0.16.11, ArviZ 1.3.0 (arviz-stats 1.3.3, arviz-plots 1.3.2), NumPy 2.5.4.
