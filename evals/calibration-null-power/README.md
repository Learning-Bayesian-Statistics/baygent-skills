# Calibration verdict: false-alarm and power evidence

`bayesian-workflow/scripts/calibration_check.py` calls a model well calibrated
only if ArviZ's `pot_c` uniformity test passes at α = 0.01 on both the raw PIT
and the central coverage `2·|PIT − 0.5|`. This record measures how often that
verdict flags a **correct** model (false alarms) and a **misspecified** one
(power). Every replicate runs the real `prepare_pit_values` and
`assess_calibration` path: [run_null_power.py](run_null_power.py).

- n = 500 observations unless the setting says otherwise; 4 × 1000
  posterior/predictive draws (an even total, the setting that exposed the
  exact-0.5 PIT artifact).
- PPC nulls draw `y` and `y_rep` from the same predictive distribution. LOO
  settings use conjugate normal models with exact posterior draws (no MCMC
  noise), hierarchical ones with `y_ij ~ N(θ_j, 1)`, `θ_j ~ N(0, τ)`.
- Three counts per setting: `test_failed` (a `pot_c` test rejected),
  `misfit_claimed` (the verdict reports misfit; an `inconclusive` verdict is no
  claim) and `allowance_used` (LOO-PIT with 1 to 0.5·√n high-Pareto-k values,
  see below). PPC settings are gated on `test_failed`, LOO settings on
  `misfit_claimed`, which is what the user sees.
- Bars: nulls need a Wilson 95% upper bound below 5%; gated misfits need a rate
  of at least 80%. Nulls use 1,000 datasets (300 at n ≥ 2,000 with one
  observation per group), power settings 500–1,000.

Results: [results.json](results.json), arviz-stats 1.3.3. The numbers depend only
on NumPy and arviz-stats (PyMC is not used), which both supported stacks share,
so one run covers PyMC 5 and 6. **Every gated setting passes.**

## What the verdict does on correct models

| Setting | Misfit claims [95% CI] | High-k allowance in use |
|---|---|---|
| PPC, continuous | 2.4% [1.6, 3.6] (test failures) | — |
| PPC, Poisson(3) | 1.1% [0.6, 2.0] (test failures) | — |
| PPC, Bernoulli(0.3) | 3.3% [2.4, 4.6] (test failures) | — |
| LOO, conjugate normal | 2.6% [1.8, 3.8] | 0% |
| LOO, hierarchical, 5–50 obs/group, τ = 1 or 0.3 | 1.0–2.5% (upper bounds ≤ 3.7%) | 0–8% |
| LOO, hierarchical, 2 obs/group, n = 500 | 1.1% [0.6, 2.0] | 48% |
| LOO, big groups + 10 singletons, n = 500 | 2.9% [2.0, 4.1] | 100% |
| LOO, big groups + 24 singletons, n = 2,000 | 2.1% [1.4, 3.2] | 58% |
| LOO, 1 obs/group (n = 500–5,000) or 2 obs/group at n = 2,000 | 0% (upper bounds ≤ 1.3%) | 0% (all above it) |

Two tests at α = 0.01 would give at most 2% if `pot_c` were exact. On iid
uniform PIT values (n = 500, 3,000 replicates) `pot_c` rejects 1.27% (raw) and
1.53% (coverage), so the two-test verdict false-alarms about 2.7% of the time.
The rates above are consistent with that size.

## Power

| Misspecification (n = 500) | Test fails | Verdict claims misfit |
|---|---|---|
| PPC: predictive SD 0.67× the truth (over-confident) | 100% | 100% |
| PPC: 0.5·SD location shift | 100% | 100% |
| PPC: predictive SD 1.5× (under-confident) | 100% | 0% |
| PPC: predictive SD 1.2× (reported, not gated) | 99.5% | 0% |
| LOO: assumed noise SD off by 1.5× or 0.67× | 100% | 100% |

In-sample PPC-PIT reports an under-confident failure as `inconclusive
(in-sample)` (next section), so it never claims under-confidence as misfit; with
a pointwise log-likelihood, LOO-PIT does.

## Unreliable LOO-PIT values (high Pareto-k)

Observations with Pareto-k above `good_k` have unreliable LOO-PIT values. A
failed test is still reported as misfit while at most 0.5·√n observations are
above `good_k` (11 at n = 500, 22 at n = 2,000), and as
`inconclusive (LOO unreliable)` beyond that.

The allowance is an **empirical calibration, not a bound**. `pot_c` tests every
order statistic, so a few adversarially placed PIT values can make it reject:
moving only 0.5·√n iid-uniform values to the edge of [0, 1] made it reject every
time in a review check. In the models here, PSIS errors on high-k points pull
LOO-PIT values mildly toward 0.5, and the correct-model rows above stay near the
two-test size with the allowance in use. Pareto-k below `good_k` does not
guarantee an accurate LOO-PIT value either. These are exact-posterior Gaussian
and conjugate families; other likelihoods may behave differently.

| Setting | Test failed | Misfit claimed | Allowance in use |
|---|---|---|---|
| Correct, 1 obs/group, J = 5,000 (S = 1,000) | 48% (145/300) | 0% | 0% |
| Correct, 1 obs/group, J = 2,000 | 7.3% | 0% | 0% |
| Correct, 2 obs/group, J = 1,000 | 2.3% | 0% | 0% |
| 5% outliers (noise SD 5), 10 obs/group, gated | 100% | **99.8%** [98.9, 100] | 98% |
| 5% outliers, 5 obs/group | 99.8% | 88.4% | 89% |
| Noise SD 1.5×, 1 obs/group | 100% | 0% (limitation) | 0% |

With one observation per group about 1 in 5 values is above `good_k`, and at
large n the test fails on correct models, so those failures must not become
misfit claims. Outliers raise Pareto-k *and* break calibration, so a few high-k
values must not hide misfit: the earlier rule (inconclusive whenever any value is
above `good_k`) reported misfit in 0 of 100 datasets of the 10-obs/group outlier
design in a pre-study. The price is the last row: with one observation per
group, even a clear misfit reads inconclusive, and the script points to
refit-based LOO (`azs.reloo`, `azs.loo_kfold`).

The 0.5·√n value came from that pre-study (100 datasets per setting, not
committed), which compared share cutoffs and multiples of √n. A 5% share cutoff
reached 7% false claims and √n reached 5% (n = 2,000, 2 obs/group); 0.5·√n kept
every correct-model setting it tried at or below 2%. The gated settings above
are the committed evidence.

## The in-sample PPC-PIT limitation (why LOO-PIT is the default)

In-sample PPC-PIT scores each observation against a posterior that already saw
it. For a **correct** hierarchical model, that pushes PIT values toward 0.5 and
the test reports "under-confident":

| Observations per group (J groups) | In-sample PPC-PIT test fails | LOO-PIT misfit claims |
|---|---|---|
| 1 (J = 500) | 100% | 0% (1.7% fail, all inconclusive) |
| 2 (J = 250) | 100% | 1.1% |
| 5 (J = 100) | 96.8% | 2.5% |
| 10 (J = 50) | 45.4% | 1.4% |
| 10 (J = 50), τ = 0.3 | 9.6% | 1.4% |
| 50 (J = 10) | 2.6% | 1.0% |

`calibration_check.py` therefore uses LOO-PIT whenever a pointwise
log-likelihood exists, and rates an under-confident in-sample PPC-PIT failure as
`inconclusive (in-sample)` rather than as misfit.

## Reproduce

```bash
python evals/calibration-null-power/run_null_power.py --out results.json
python evals/calibration-null-power/run_null_power.py --only loo_null_conjugate --reps 100 --out quick.json
```

Replicate seeds depend on a setting's position in `SETTINGS`, so add new
settings at the end to keep the others' draws. The fast and slow tests in
`evals/smoke/test_calibration_check.py` and the mutation gate
`evals/smoke/calibration_mutants.py` guard the same verdict code.
