# Plan: daily support tickets, overdispersed counts

## Question
What drives the daily spikes in support tickets (5–15 on most days, sometimes 40+), given
`day_of_week` and `release` (was there a product release that day)? The variance looks larger than
the mean.

## Data
No file was provided, so I simulate a realistic 180-day dataset (`data/tickets.csv`) and label it
synthetic everywhere. To make model criticism do real work, the simulator includes structure the
user did not name:
- a weekday/weekend pattern (B2B SaaS: Monday is busiest, weekends are quiet)
- releases roughly every two weeks (Tue–Thu) plus a few hotfixes, multiplying tickets ~3×
- a smaller spillover on the day after a release
- slow growth over the 6 months (customer-base growth)
- 2 unrecorded incident days (outages), which no predictor explains
- negative-binomial noise
The true values are saved to `data/true_params.json` and used only after fitting, for a
parameter-recovery check. Model choices come from the checks, not from knowing the truth (I
generated the data, so the report says so).

## Models (log link, so effects are multiplicative)
- **M0 Poisson**: dow + release. The baseline that the "variance > mean" observation argues against.
- **M1 NegBinomial**: dow + release. The model the user asked for.
- **M2 NegBinomial, extended**: M1 + day-after-release + linear time trend. Fitted because the two
  most common omissions in ticket data are release spillover and customer growth. It is kept only
  if M1's residual checks and LOO support it.

Priors: intercept Normal(log 9, 0.5) (user said most days have 5–15); dow ZeroSumNormal(σ=0.5);
release Normal(0, 1); overdispersion φ⁻¹ᐟ² ~ Exponential(1), which shrinks toward Poisson (the
nested base model) and is named `overdispersion`, not `alpha`; trend Normal(0, 0.3) per SD of
time; post-release Normal(0, 0.5).

## Workflow (skill steps 1–10)
Prior predictive → nutpie (low-rank, 4 chains, fixed seed) → save `.nc` → `diagnose_model.py` →
PPC (dist, rootogram, max / days ≥ 40 / variance t-stats) → `calibration_check.py` (LOO-PIT) →
residuals vs time and vs post-release → LOO comparison → `psense_summary` → scenario predictions
via `pm.set_data` (P(≥40 tickets) by dow × release, averaged over draws) → `check_diagnostics.py`
→ report.md.

## Silent-failure risks, red-team checks and pass bars
1. **Day-of-week label alignment.** pandas `dayofweek` (Mon=0) against the coords order. *Check:*
   unit test of the mapping, and recovery of the true dow effects. *Pass:* the test passes and the
   posterior ranks Monday highest and Saturday lowest, matching the truth.
2. **Feature engineering for post-release / time.** An off-by-one shifts the spillover onto the
   wrong day. *Check:* unit tests on hand-built calendars. *Pass:* tests pass.
3. **Scenario predictions with `pm.set_data`.** Every `pm.Data` must be reset (dow, release, post,
   time) with matching coords; forgetting one silently mixes designs. *Check:* re-predicting the
   observed design must reproduce the in-sample posterior-predictive mean. *Pass:* agreement
   within Monte Carlo error (|diff| < 3 MCSE, or < 2% of the mean).
4. **Overstated driver claims.** Release days are scheduled, not randomized, so "release causes X"
   is not identified by this model. *Check:* an independent adversarial reviewer reads the report
   and code. *Pass:* no causal claim without a caveat, and every number in the report traces to a
   saved artifact.

TDD: pure logic (simulator invariants, features, P(≥k) helper, model coords) goes in
`tickets.py`, with tests written first in `tests/test_tickets.py`.
