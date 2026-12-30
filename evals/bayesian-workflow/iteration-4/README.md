# Iteration 4 — bayesian-workflow 1.6 (PyMC 6.3 / ArviZ 1.3 refresh)

With-skill runs only, one run per scenario, on a pre-release draft of version 1.6. The scripts and
docs were corrected after these runs, partly because of them. All prompts ship without data, so every
run simulated its own data and says so.

- `benchmark.json`: 74/77 assertions pass (96%). Two failures come from assertions that contradict
  the current skill (a fixed 2×/4× dse threshold; "not pip"), listed under `stale_assertions`; the
  third is a real miss. On the 58 assertions shared with iteration 3 (6 scenarios graded in both),
  55 pass vs 52 then, but that is not a skill effect: three of the five gains are the "companion
  analysis notes file" assertion, which iteration 3 failed because its subagents could not write
  files and iteration 4 passed because the orchestrator saved each report. Net of that it is 52 vs
  52 (two gains in prior-elicitation, two losses in model-comparison), one run each.
- Every run used the PyMC 6.3.2 / ArviZ 1.3 environment, so these runs say nothing about PyMC 5.
- The assertions check that the workflow was followed, not that the answers are right: none
  compares estimates with the simulated truth. See "Recovery" below for a post hoc check.
- `<scenario>/with_skill/grading.json`: independent grader (skill-creator `agents/grader.md`),
  graded from the output files.
- `<scenario>/eval_metadata.json`: `changed_in_iteration_4` lists the assertions rewritten after
  the decision to drop the 94% HDI, hardcoded-chains and seed-style mandates.
- `trigger_results.json`: description trigger check (confounded by the installed skill copy; see
  the file).

Committed: reports, answers, code, grades. Not committed: InferenceData (`*.nc`, ~600 MB), figures,
simulated data and the raw JSON outputs that some reports and grades mention; rerun a scenario's `run_all.sh`, where it has one, to regenerate them. Some reports start
with an HTML comment: the harness blocked subagents from writing report files, so the orchestrator
saved them from the agent's final message.

## Recovery (reported by the runs, verified post hoc)

Every run simulated data with known values and compared its estimates with them. An independent
post hoc check ([post_hoc_recovery.json](post_hoc_recovery.json)) re-ran each simulator from its
seed, recomputed the primary estimates from the saved draws and compared them with the truth
files: 24 of 26 estimands are inside their 89% ETI (the two misses are the hierarchical ones
below, which that report states), worst \|z\| 2.3, and every recovery claim it could check
matches. It was not pre-registered, and one dataset per scenario says nothing about coverage
rates. Its notes worth knowing: the prior-sensitivity report does not mention that the
informative no-trend fit's interval [0.708, 0.849] just excludes the true RR 0.85, and the
divergence answer's "tail ESS >= 400" holds with ArviZ 1.3's default tail quantiles but not
with the classic 5%/95% ones.

| Scenario | What the run reported |
|---|---|
| count-data-overdispersion | True weekday effects inside their 89% ETIs; one planted spike indistinguishable from noise |
| hierarchical-schools | Between-school SD and ICC covered; average-school mean and within-school SD missed on an atypical draw (within-school SD above 99.4% of simulated datasets); SBC over 100 simulations gave 89% coverage 0.88–0.93, 50 fixed-truth datasets 0.82–0.92 |
| logistic-regression-churn | All coefficients within \|z\| ≤ 0.63 of the truth; the planted nonlinearity was detected |
| model-comparison-houses | Every 89% ETI covers its true value |
| prior-elicitation-report | True effect −8 mmHg inside the 89% ETI, at the posterior's 9th percentile |
| prior-sensitivity-check | True RR 0.85 inside the weak-prior ETI; near the upper edge under the informative prior |
| troubleshooting-divergences | Fixed model matches the exact quadrature answer (RMSE 0.009) |

For the next iteration, add a pre-registered assertion per scenario, e.g. "for simulated data,
compares the primary estimand with its true value and investigates any miss (e.g. with
simulation-based calibration) rather than explaining it away", and have the grader check it
against the saved truth files.
