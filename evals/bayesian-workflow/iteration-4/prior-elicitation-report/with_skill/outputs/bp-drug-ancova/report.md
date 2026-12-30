# Effect of the New Drug on Systolic Blood Pressure — Bayesian Analysis Report

> **Data notice.** No trial data were supplied for this analysis. Every number below comes
> from a **realistic synthetic (simulated) dataset** of 80 drug and
> 80 placebo patients, built to match the study description. The
> analysis code re-runs unchanged on the real trial file (same columns; see Limitations 1).
> The simulated true drug effect was −8.0 mmHg; this sample's
> estimate (−6.0 mmHg) is smaller by chance (see Appendix, Validation checks).
> **Do not cite these numbers as trial results.**

## Executive Summary

Patients on the drug ended the study with systolic blood pressure (SBP) about
**6.0 mmHg lower** than comparable placebo patients. "Comparable" means patients
who started at the same baseline. There is an 89% probability that the true average reduction
lies between **3.5 and 8.4 mmHg** (95% probability:
3.0 to 9.1 mmHg).

* **Does it lower blood pressure?** Almost certainly. The probability is above 99.9%, i.e.
  more than 999 in 1000.
* **Is the reduction larger than 5 mmHg?** Probably, but not certainly:
  about 74 in 100.
* **Is it larger than 10 mmHg?** Very unlikely: fewer than 1 in 100.

The direction and rough size of the effect hold whether we start from our own expectations,
from a deliberately skeptical position ("the drug probably does nothing"), or from almost no
prior assumption.
The skeptical starting point lowers the chance of a reduction above 5 mmHg from
74 to 63 in 100. The most
important caveats are that (1) the data are synthetic, and (2) the analysis covers efficacy
only (one follow-up reading), not safety.

### Key numbers for the board

| Question | Answer (primary analysis) |
|---|---|
| Average SBP reduction vs placebo | 6.0 mmHg |
| Plausible range (89% equal-tailed credible interval) | 3.5 to 8.4 mmHg lower |
| Plausible range (95% equal-tailed credible interval) | 3.0 to 9.1 mmHg lower |
| Probability the drug lowers SBP at all | > 99.9% (more than 999 in 1000) |
| Probability the reduction exceeds 5 mmHg | 74% (about 74 in 100) |
| Probability the reduction exceeds 10 mmHg | 0.5% (fewer than 1 in 100) |
| Expected share of patients with follow-up reading < 140 mmHg | drug 35% vs placebo 19% (difference 16 percentage points, 89% equal-tailed interval 9 to 23) |
| Patients treated per one extra patient below 140 mmHg | about 6 (89% equal-tailed interval 4.4 to 10.6; 6.2–7.2 as point estimates across the five model versions) |
| Same direction under a skeptical prior? | Yes: 5.5 mmHg reduction, > 99.9% probability it lowers SBP at all |

The 5 mmHg and 10 mmHg thresholds are illustrative benchmarks. The clinical team should
confirm which reduction counts as clinically meaningful for this indication. The "< 140 mmHg"
row uses a single clinic reading, not a formal diagnosis of controlled hypertension.

## How the Analysis Works (Plain Language)

1. **What we assumed about how the data arise.** Each patient's follow-up blood pressure
   depends mostly on their starting blood pressure. Patients who start higher tend to end
   higher, but not one-for-one, because single readings bounce around ("regression to the
   mean"). On top of that, being on the drug shifts the follow-up reading by some amount.
   That amount is the **drug effect** we want to learn. Everything else is patient-to-patient
   scatter.
2. **What we believed before seeing the data.** Experience with similar drugs suggested the
   effect is probably between 20 mmHg lower and 5 mmHg higher. We turned that sentence into a
   probability distribution (the **prior**). Before the data, the prior probability that
   the drug lowers blood pressure was 88%.
3. **Sanity-checking those beliefs.** Before using the trial measurements, we simulated
   1,000 fake trials from our assumptions. Only 0.19%
   of simulated readings were physiologically implausible (below 80 or above 220 mmHg), so our
   starting assumptions are sensible.
4. **Learning from the data.** We combined the prior with the 160 patients'
   measurements to get the **posterior**: our updated, data-informed belief about the drug
   effect. With 160 patients the data dominate: compared with an almost-flat prior,
   ours moves the estimate by about 0.1 mmHg. A skeptic's
   prior moves our estimate by about 0.5 mmHg and lowers the chance
   of a reduction above 5 mmHg from 74 to
   63 in 100.
5. **Checking the model.** We confirmed the computation worked and that data simulated from
   the fitted model look like the observed data, and we found no sign that the model's
   prediction ranges are too narrow or too wide.
6. **Stress-testing.** We re-ran the analysis with a skeptical prior, a nearly assumption-free
   prior, and two alternative model structures. All five versions agree the drug lowers SBP,
   by about 5.5–6.0 mmHg. They differ on how likely the reduction exceeds
   5 mmHg (63–74 in 100).

Unlike a p-value, which only tells us how surprising data at least this extreme would be if the
drug did nothing, a Bayesian credible interval answers the board's question directly: given the
data and our prior, where is the drug effect likely to be, and how likely is it to exceed a
clinically meaningful size?

## Data and Question

| | |
|---|---|
| Source | Synthetic randomized, placebo-controlled trial (simulated; seed 2761). File: `data/bp_trial_synthetic.csv` |
| Sample size | 160 patients (80 drug, 80 placebo), one baseline and one follow-up reading each |
| Key variables | `sbp_pre`: systolic BP at baseline (mmHg); `sbp_post`: systolic BP at follow-up (mmHg); `treated`: 1 = drug, 0 = placebo |
| Question | By how much does the drug change average follow-up systolic BP compared with placebo, for patients with the same baseline BP? |

![Data overview](data_overview.png)

Enrolment required a baseline SBP of 140 to <180 mmHg (observed 140.0–178.3). The two arms started at almost the same level: mean baseline
154.7 mmHg (drug) vs 155.6 mmHg
(placebo). No values are missing. Blood pressure fell in **both** arms:
−10.1 mmHg on the drug and −4.4 mmHg
on placebo (mean change). The placebo fall is expected, from regression to the mean (patients
were enrolled because their reading was high) plus placebo/attention effects. This is why the
drug arm's own drop overstates the drug's effect, and why the comparison with placebo is
essential. The simple difference in mean change is −5.7
mmHg. The model below refines this by adjusting for each patient's baseline. Baseline and
follow-up readings correlate at 0.57.

## Model Specification

![Model graph](model_graph.png)

The model graph shows the directed structure of the generative process. Plates indicate replicated structure (e.g., over observations or groups). Shaded nodes are observed; unshaded nodes are latent parameters or hyperparameters with priors.

**Generative story.** Each patient arrives with a baseline reading. Their expected
follow-up reading equals a common level (`intercept`), plus a fraction (`baseline_slope`) of
how far their baseline sits above or below the trial average (155.2 mmHg), plus
the drug effect (`treatment_effect`) if they were randomized to the drug. The observed
follow-up reading scatters around that expectation with a bell-shaped spread of size `sigma`.
This is the Bayesian version of the standard pre/post trial analysis (ANCOVA). It is usually
more precise than comparing raw changes. (In both, the placebo comparison is what removes
regression to the mean.)

| Parameter | Prior | Justification |
|-----------|-------|---------------|
| `treatment_effect` (mmHg) | Normal(−7.5, 6.38) | Elicited from the team's knowledge that similar drugs give effects "anywhere from −20 to +5 mmHg". PreliZ maximum-entropy elicitation puts exactly 95% of the prior probability in [−20, +5]. Implied prior probabilities: benefit 88%; reduction > 5 mmHg 65%. |
| `intercept` (mmHg) | Normal(145, 12.8) | Expected follow-up SBP of a placebo patient at the average baseline. Patients enrolled at 140 to <180 mmHg should remain around 120–170 mmHg (95% of prior mass). |
| `baseline_slope` | Normal(0.60, 0.26) | Repeated SBP readings correlate about 0.5–0.8, and some regression to the mean is expected, so 95% of prior mass is in [0.1, 1.1]. |
| `sigma` (mmHg) | Gamma(7.32, rate 0.635) | Patient-level scatter (visit-to-visit variability plus differences in response). Typically about 8–12 mmHg, so 95% of prior mass is in [4, 20] (prior mean 11.5). Gamma keeps it positive and away from zero. |

![Prior elicitation](prior_elicitation.png)

**How "−20 to +5 mmHg" became a prior.** The statement was read as "we would be surprised
(1 in 20) to see an effect outside −20 to +5 mmHg". Among all bell-shaped (Normal)
distributions with 95% of their probability in that range, PreliZ picks the least
committal one (maximum entropy). That is a Normal centred at the midpoint,
−7.5 mmHg, with standard deviation 6.38 mmHg. The same recipe
was used for every parameter, so each prior is a documented translation of a plain-language
statement. The dotted red curve shows the skeptical alternative used in the sensitivity
analysis.

## Prior Predictive Check

![Prior predictive](prior_predictive.png)

The prior predictive distribution shows the data the model would generate before seeing any observations, using only the priors. Plausible Bayesian models produce prior predictive samples that span — but do not wildly exceed — the range of the observed data. Tightly bunched priors that exclude the observed range indicate priors that are too narrow; priors that produce wildly implausible values (e.g., negative blood pressure, billion-dollar daily revenue) indicate priors that are too wide and should be tightened before sampling.

**Assessment:** The priors generate follow-up readings mostly between
94 and 188
mmHg (1st–99th percentile), comfortably spanning the observed
117–181 mmHg without
being bunched around it. Only 0.19% of simulated readings
fall below 80 or above 220 mmHg, far under the 10% threshold for tightening. The implied
drug-minus-placebo difference in simulated trials ranges from about
−18.6 to +2.3
mmHg (89% equal-tailed interval), consistent with the prior's own 89% equal-tailed interval
for the drug effect (−17.7 to +2.7 mmHg). The priors were not revised after
this check.

## Sampling and Convergence

| Diagnostic | Value | Threshold | Status |
|------------|-------|-----------|--------|
| Max R-hat | 1.001 | ≤ 1.01 | ✓ |
| Min ESS (bulk) | 14,431 | ≥ 100 × n_chains (= 400) | ✓ |
| Min ESS (tail) | 6,454 | ≥ 100 × n_chains (= 400) | ✓ |
| Divergences | 0 | 0 (or near zero) | ✓ |

![Trace](trace.png)

![Rank](rank.png)

Rank-vline trace plots check chain mixing. Well-mixed chains show overlapping rank distributions across chains — the vertical lines (one per chain) sit close to the uniform expectation. Visible separation between chains, monotone drift, or stuck chains indicate non-convergence and the posterior should not be interpreted.

**Assessment:** The diagnostics harness rates convergence **excellent**:
"All convergence diagnostics passed (R-hat ≤ 1.01, ESS adequate, no divergences)." There was no tree-depth saturation and E-BFMI was
satisfactory in all chains. Visually, the 4 chains overlap in the trace and rank
plots. (The harness flags R-hat as passing but did not record its maximum. The 1.001
above comes from the `azs.summary` cross-check.)

## Posterior

![Forest](forest.png)

The forest plot shows posterior medians (points) and credible intervals (lines) for the parameters of interest. Wide intervals indicate parameters the data are only weakly informative for; narrow intervals concentrated away from zero indicate strong evidence in a direction.

*Here the forest plot shows the drug effect under the primary analysis (top) and the four
robustness analyses. Thick lines are 50% and thin lines 89% equal-tailed intervals; the dots
are posterior means (the arviz-plots default), not medians.*

| Parameter | Mean | SD | 89% ETI | P(>0) |
|-----------|------|----|---------|-------|
| `treatment_effect` (mmHg) | −5.99 | 1.53 | [−8.45, −3.51] | < 0.001 |
| `intercept` (mmHg) | 150.84 | 1.11 | [149.08, 152.63] | 1.00 (not informative) |
| `baseline_slope` | 0.71 | 0.08 | [0.58, 0.83] | 1.00 |
| `sigma` (mmHg) | 10.17 | 0.58 | [9.29, 11.12] | positive by definition |

ETI = equal-tailed interval: the central range holding 89% of the plausible values, with
5.5% cut from each tail. 89% is ArviZ's default and has no special status. The 95% ETI for
the drug effect, given for comparability with conventional trial reports, is
[−9.05, −3.00].

![Drug effect posterior](posterior_treatment_effect.png)

![Prior vs posterior](prior_posterior.png)

*Prior (blue) and posterior (orange) for each parameter. The data narrowed every belief
sharply. For the drug effect, the prior's ±12.5 mmHg uncertainty
shrank to about ±3.0 mmHg (both ±1.96 SD, a normal approximation to a 95%
interval).*

**Substantive interpretation.** The drug lowers average follow-up systolic BP by about
6.0 mmHg relative to placebo, for patients with the same baseline. The direction of
the effect is essentially certain: all 8,000 posterior draws are below zero. The
magnitude is moderately uncertain. Reductions between about 3.5 and
8.4 mmHg are all plausible, so whether the effect clears a 5 mmHg benchmark
has a probability of 74%, not near-certainty. Translated into patients:
if everyone in a group like this trial took the drug, the model expects about
35% to have a follow-up reading below 140 mmHg (89% equal-tailed interval
30%–41%). On placebo it would be about
19% (89% equal-tailed interval
15%–24%). That is roughly one extra
patient below 140 mmHg for every 6 treated (89% equal-tailed interval 4.4 to
10.6). These shares are expected probabilities averaged over the trial's baseline
values, not simulated single readings, so they do not depend on how a patient's two
hypothetical readings (on drug vs on placebo) would correlate, which the data cannot reveal.
The baseline slope of 0.71 (below 1) shows follow-up
readings only partly track baseline. Adjusting for baseline (ANCOVA) is more precise than
analysing raw changes; the placebo comparison is what removes regression to the mean.

## Posterior Predictive Check

![Posterior predictive](posterior_predictive.png)

The posterior predictive distribution shows what the fitted model implies the data should look like. A well-fitting model produces replicated samples that closely overlap the observed data across the full range. Systematic discrepancies — the model under-predicts the tails, misses a mode, or over-disperses — indicate model misspecification and should be addressed before drawing conclusions.

**Assessment:** The replicated datasets (blue) overlap the observed follow-up readings (black)
across the whole range. Targeted checks in `ppc_tstats.json` cover each arm's mean, SD and share
of readings below 140 mmHg (observed: drug 40%,
placebo 21%), plus the overall minimum and
maximum. All observed values sit inside the replicated 89% equal-tailed ranges, with
posterior predictive p-values between 0.28 and 0.66 (values near 0 or 1
would signal misfit). The residual plot shows no trend with baseline. The placebo arm's
residuals are somewhat more spread out than the drug arm's (SD 10.9 vs
9.1 mmHg). A model with a separate spread per arm was therefore fitted (see
Model Comparison). It leaves the average drug effect unchanged (−5.97 vs
−5.99 mmHg). It does put 94% probability on a
smaller spread in the drug arm. That lowers the expected extra share below 140 mmHg from about
16 to 14
percentage points (about 7 rather than 6 treated
per extra patient).

![Residuals](residuals.png)

## Calibration

![PIT ECDF](pit_ecdf.png)

The PIT-ECDF plot tests whether the model's predictive distribution is calibrated. It shows the ECDF of the PIT values minus the uniform CDF (ΔECDF); a calibrated model stays near zero, and the annotation gives the `pot_c` p-value. Above zero then below means intervals that are too narrow (over-confident); below then above means too wide (under-confident); a one-sided bulge means location bias. Say whether these are LOO-PIT or in-sample PPC-PIT values (`pit_method` in `calibration.json`); for discrete outcomes, note that the PIT is randomized.

![Coverage](pit_coverage.png)

The coverage plot asks the same question in coverage units: do nominal central predictive intervals (50%, 80%, 95%) contain that fraction of the observations? Above zero, intervals cover more than nominal (under-confident); below zero, less (over-confident).

**Assessment:** The harness rates calibration **excellent
(well-calibrated)**. These are **LOO-PIT** values (`pit_method` =
`loo_pit`): each patient is predicted by a model that did not see that patient. The
`pot_c` uniformity test gives p = 0.46 (PIT) and
p = 0.39 (coverage) at significance level
0.01, so no departure is detected. The mean coverage
deviation is 0.013. LOO is reliable here: the
largest Pareto k is 0.23, well below the 0.7 threshold. A
passed check means this test found no miscalibration of the predictions overall. It does not
prove calibration within every subgroup.

## Model Comparison

| Model | ELPD | SE | ΔELPD | Weight |
|-------|------|----|-------|--------|
| ANCOVA, separate spread per arm | −599.12 | 8.83 | 0.00 | 0.62 |
| ANCOVA, shared spread (**primary**) | −599.39 | 8.91 | −0.27 (dse 1.58) | 0.37 |
| Change-score (baseline slope fixed at 1) | −604.33 | 9.36 | −5.21 (dse 3.59) | 0.02 |

**Assessment:** The two ANCOVA versions predict equally well: the difference of
0.27 is far smaller than its standard error of
1.58, and `p_worse` = 0.57.
ArviZ flags `|elpd_diff| < 4`, so they are practically indistinguishable. We keep the simpler shared-spread model, designated as primary before the
alternatives were fitted. The
separate-spread model gives the same drug effect: −5.97 mmHg,
89% ETI [−8.52, −3.47]. The change-score model, i.e. the "just compare
before/after differences" analysis, probably predicts somewhat worse (ΔELPD
−5.21 ± 3.59, `p_worse` =
0.93). Its estimate is similar
(−5.78 mmHg, [−8.29, −3.20]) but slightly less
precise. Stacking weights describe the best predictive mix, not the probability that a model is
"true".

## Prior Sensitivity

![Prior sensitivity](psense.png)

| Parameter | Prior CJS | Likelihood CJS | Diagnostic |
|-----------|-----------|----------------|------------|
| `treatment_effect` | 0.009 | 0.079 | Low prior sensitivity; data-driven ✓ |
| `intercept` | 0.004 | 0.077 | Low prior sensitivity; data-driven ✓ |
| `baseline_slope` | 0.025 | 0.081 | Low prior sensitivity; data-driven ✓ |
| `sigma` | 0.004 | 0.120 | Low prior sensitivity; data-driven ✓ |

Beyond these small perturbations (power-scaling), we also re-ran the whole analysis under
genuinely different priors for the drug effect (a "community of priors"):

| Prior on the drug effect | Who might hold it | Mean effect | 89% ETI | P(lowers SBP) | P(reduction > 5 mmHg) |
|---|---|---|---|---|---|
| Normal(−7.5, 6.378), **elicited (primary)** | The team, based on similar drugs | −5.99 | [−8.45, −3.51] | > 0.999 | 0.74 |
| Normal(0.0, 6.08), **skeptical** | A doubter: centred on no effect, only 5% chance of a reduction > 10 mmHg | −5.52 | [−7.94, −3.03] | > 0.999 | 0.63 |
| Normal(0.0, 25.0), **vague reference** | Someone with no prior view | −5.86 | [−8.44, −3.30] | > 0.999 | 0.71 |

**Assessment:** The harness rates prior sensitivity **low sensitivity** (no
parameter flagged; every prior CJS is below 0.05). Every likelihood CJS exceeds 0.05, the
"likelihood-driven" pattern: the data, not the prior, determine the answer. Under all three
priors, the drug almost certainly lowers blood pressure, by roughly
5.5–6.0 mmHg. The one conclusion that moves with the prior is how confidently the effect exceeds
5 mmHg: 63% (skeptical) to 74% (elicited).
The board should treat "exceeds 5 mmHg" as likely, not established.

## Limitations and Threats

This section is mandatory. Rank threats by severity. For each: state the assumption that might be violated, the direction of bias if violated, and what additional data or design would resolve the threat.

1. **Synthetic data.** All numbers come from simulated patients, so nothing here is evidence
   about the real drug. *Resolve:* run `export BP_TRIAL_CSV=/path/to/trial.csv` (columns
   `patient_id, group, treated, sbp_pre, sbp_post`), then re-run steps 01–04, the three skill
   diagnostic scripts and `05_build_report.py` (or simply `./run_all.sh`). Step 01 then
   validates and describes the real file instead of simulating. Step 05 stops if a main claim
   (direction, thresholds, convergence, calibration, prior robustness, PPC ranges, model
   comparison) no longer holds; the purely visual sentences (residual plot, chain overlap)
   must be re-read by hand.
2. **Randomization, allocation concealment and blinding are assumed.** The causal reading
   ("the drug causes the reduction") rests on them. If clinicians or patients knew the
   allocation, or allocation was not random, the effect is most likely **overstated**.
   *Resolve:* confirm the randomization and blinding procedures, and check balance on other
   prognostic factors (age, sex, background medication).
3. **One follow-up reading per patient.** Office readings are noisy, and one time point says
   nothing about how durable the effect is or how it varies through the day. This widens
   uncertainty and does not bias the average. *Resolve:* repeated or ambulatory (24-hour)
   measurements, analysed with a longitudinal (multilevel) model.
4. **Missing data / dropout.** None in this dataset. In a real trial, if dropouts relate to
   response or side effects, a complete-case analysis is biased (direction depends on who drops
   out). *Resolve:* report dropout by arm; analyse all randomized patients, modelling or
   imputing missing follow-ups.
5. **Generalizability and heterogeneity.** Only patients with baseline SBP 140.0–178.3 mmHg were
   included, and the model assumes the same average effect for everyone. The effect may differ
   in severe hypertension or in subgroups. *Resolve:* pre-specified interaction terms (e.g. drug
   × baseline, drug × age) with shrinkage priors.
6. **Efficacy only.** No adverse events, adherence or hard outcomes (stroke, heart attack) are
   analysed. A benefit–risk decision needs them.
7. **Normal scatter with one shared spread.** The checks did not detect a violation, and the
   separate-spread and change-score models give the same average drug effect. The
   separate-spread model does favour a smaller spread in the drug arm
   (94% probability), which changes the "share below 140 mmHg"
   translation (about 7 instead of 6 treated per
   extra patient). Here the drug effect estimate is barely affected
   (−5.97 vs −5.99 mmHg; SD 1.58 vs 1.53), helped by
   the balanced arms, but patient-level predictions are. *Resolve:* more data, or report both
   versions.

## Suggested Next Steps

The diagnostics harness (`check_report.json`) reports: *"All diagnostics are within acceptable bounds — proceed to interpretation. Translate posteriors into decision-relevant terms and document the model assumptions in the report."* Tailored
to this analysis:

1. **Run the identical pipeline on the real trial data.** The primary model, priors and
   decision quantities are all written down here. Freezing and dating this document before the
   real data are analysed would make it a pre-specified analysis plan.
2. **Agree a decision rule with the clinical team before unblinding**, e.g. "recommend if
   P(reduction > 5 mmHg) > 0.8". Today's 0.74 would not meet that
   bar, so the threshold matters. Before adopting a rule, simulate its operating
   characteristics: how often it would approve a drug of a given true effect. In this synthetic example the simulated true reduction is 8 mmHg, above 5, and the sample gives P(reduction > 5 mmHg) = 0.74, so the example rule would not have approved a drug whose true reduction exceeds 5 mmHg. Simulation shows how often that happens at the planned sample size.
3. **Add prognostic covariates** (age, sex, baseline medication) to the ANCOVA. This tightens
   the drug-effect interval at no cost to validity in a randomized trial.
4. **Pair this efficacy analysis with a safety analysis** (adverse-event rates by arm, modelled
   the same way) for a benefit–risk summary.

## Glossary

* **Prior:** what we believed about a quantity *before* seeing this trial's data, written as a
  probability distribution.
* **Posterior:** the updated belief *after* combining the prior with the data. All results in
  this report are posterior summaries.
* **Credible interval (ETI):** a range that contains the true value with a stated probability,
  given the model and data. "89% ETI [−8.45, −3.51]" means an 89% probability that the
  true average effect is in that range. ETI = equal-tailed interval, with an equal share cut
  from each tail.
* **Posterior probability, e.g. P(reduction > 5 mmHg):** the probability, given data and model,
  that a statement is true. Unlike a p-value, it answers the question directly.
* **ANCOVA:** analysis of follow-up values adjusted for baseline values, the standard and
  usually the most precise way to analyse a pre/post randomized trial.
* **Regression to the mean:** patients selected for a high reading tend to read lower next
  time even without treatment, because part of any single reading is chance.
* **Prior predictive check:** simulating data from the priors alone, to confirm the starting
  assumptions are realistic.
* **Posterior predictive check:** simulating data from the fitted model, to confirm it can
  reproduce what was observed.
* **MCMC (Markov chain Monte Carlo):** the computer algorithm that draws thousands of plausible
  values of the parameters from the posterior. R-hat and ESS check that it worked.
* **Calibration / LOO-PIT:** checks that the model's 50%, 80%, 95% prediction ranges contain
  about 50%, 80%, 95% of patients when each patient is predicted without being used to fit.
* **LOO / ELPD:** leave-one-out cross-validation, a measure of how well a model predicts new
  patients. Used to compare model versions.
* **CJS (prior sensitivity):** how much the results shift when the prior or the data are
  slightly up- or down-weighted. Below 0.05 is under the usual flag for small prior changes.
  Large prior changes are covered by the community-of-priors table.

## Appendix

### Full posterior summary (`summary.csv`, 89% ETI)

| Parameter | mean | sd | eti89_lb | eti89_ub | ess_bulk | ess_tail | r_hat | mcse_mean |
|---|---|---|---|---|---|---|---|---|
| treatment_effect | −5.986 | 1.535 | −8.447 | −3.507 | 16,007 | 6,648 | 1.000 | 0.012 |
| intercept | 150.844 | 1.113 | 149.083 | 152.630 | 14,640 | 6,864 | 1.000 | 0.009 |
| baseline_slope | 0.709 | 0.078 | 0.583 | 0.834 | 14,431 | 6,454 | 1.001 | 0.001 |
| sigma | 10.168 | 0.578 | 9.293 | 11.123 | 14,644 | 6,629 | 1.000 | 0.005 |

95% ETIs (`summary_95.csv`): treatment_effect [−9.055, −2.997]; intercept [148.693, 153.024]; baseline_slope [0.554, 0.864]; sigma [9.120, 11.374].

### Model in equations

For patient *i* = 1…160, with `pre_c_i` = baseline SBP minus 155.16 mmHg (the
trial mean) and `drug_i` ∈ {0, 1}:

```
sbp_post_i ~ Normal(mu_i, sigma)
mu_i = intercept + baseline_slope * pre_c_i + treatment_effect * drug_i
treatment_effect ~ Normal(-7.5, 6.378)
intercept        ~ Normal(145.0, 12.755)
baseline_slope   ~ Normal(0.6, 0.255)
sigma            ~ Gamma(alpha = 7.321, beta = 0.635)
```

### Validation checks

* **Parity with classical ANCOVA:** least-squares estimate −5.93
  mmHg (SE 1.60) vs posterior mean −5.99 mmHg (difference
  −0.06). Expected: with 160 patients the prior adds very
  little.
* **Recovery of the simulated truth:** the data were generated with an average drug effect of
  −8.0 mmHg. That value sits at the
  9th percentile of the posterior: inside the
  89% and 95% ETIs, but toward the edge. The raw data in this particular sample show a smaller
  effect (simple difference in mean change −5.7 mmHg),
  i.e. ordinary sampling variability with 80 patients per arm. The seed was
  fixed before fitting and not changed afterwards. The implied true baseline slope
  (0.746) is inside its 89% ETI
  [0.58, 0.83].
* **Unit tests:** `test_bp_lib.py` (data simulation, prior elicitation mass, sign conventions,
  per-arm variance indexing, summary helpers), all passing.

### Reproducibility

| Item | Value |
|---|---|
| Software | PyMC 6.3.2, nutpie 0.16.11, arviz-stats 1.3.3, arviz-plots 1.3.2, PreliZ 0.28.0 |
| Sampler | nutpie NUTS with low-rank-modified mass-matrix adaptation; 4 chains × 2,000 draws after 1,000 tuning steps |
| Seeds | data `sum(map(ord, "bp-drug-trial-synthetic-data"))` = 2761; primary model `sum(map(ord, "bp-drug-ancova-v1"))` = 1578; skeptical 1906, vague 1482, change-score 2100, separate-spread 2014 |
| Code | `01_simulate_data.py` → `02_elicit_priors.py` → `03_fit_model.py` → `04_sensitivity_and_comparison.py` → skill scripts `diagnose_model.py`, `calibration_check.py`, `check_diagnostics.py` → `05_build_report.py` |
| Re-runs | Re-running `03_fit_model.py` and `04_sensitivity_and_comparison.py` reproduced `key_results.json` and `prior_community.json` exactly |

### Technical notes

* The calibration verdict uses the skill's `calibration_check.py` (LOO-PIT, `pot_c` test,
  α = 0.01). Diagnostics come from `diagnose_model.py` +
  `check_diagnostics.py`. Their JSON outputs are in this folder.
* `azp.plot_prior_posterior` (arviz-plots 1.3.2) drew this unimodal,
  Gaussian posterior (skew ≈ 0, excess kurtosis ≈ 0) with a spurious double peak. The
  prior-vs-posterior figure is therefore built from two `azp.plot_dist` calls.
* On PyMC 6.3.2 the call `nuts_sampler_kwargs={"low_rank_modified_mass_matrix": True}`
  works but emits FutureWarnings (the PyMC 6 spelling is `nuts={"adaptation": "low_rank"}`).
  The former was kept because it also runs on PyMC 5.
* A one-off pytensor `RuntimeWarning: invalid value encountered in divide` during posterior
  predictive sampling comes from a debug-message formatter, not from the model. It does not
  affect results.
