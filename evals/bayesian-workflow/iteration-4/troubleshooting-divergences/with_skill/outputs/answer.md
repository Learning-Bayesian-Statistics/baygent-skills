# 47 divergences, R-hat 1.03, one chain stuck: what to do

## Short answer

1. **Don't interpret this fit yet.** It fails two checks:
   - 47 / 4000 = **1.2% divergent draws**. Any divergence needs a look, and more than 0.5% rates as "poor" in this workflow's thresholds.
   - **R-hat 1.03** is above the 1.01 bar. The skill reads 1.01–1.05 as "possibly not converged: run longer, investigate."

   Those numbers fit a chain that got stuck for part of the run, or one frozen not far from the other chains. A chain frozen far out in a tail usually pushes R-hat much higher (about 1.4–1.5 in the demo below).
2. **Don't paper over it.** Raising `target_accept`, running longer, or deleting the stuck chain can each make the warnings shrink or vanish while some estimates stay wrong. In the synthetic demo below, the casualty was the lower tail of the group-level SD, and through it how much the group effects shrink. The population mean was barely affected.
3. **Find out *where* it breaks before fixing anything.** Check:
   - which chain holds the divergences;
   - whether that chain is frozen or sitting in another region;
   - whether the divergences cluster at one end of a parameter, typically small values of a group-level standard deviation.
4. **Fix the cause.** In a hierarchical model, this pattern is most often a **funnel**. The fix is a **non-centered parameterization**, plus `target_accept=0.95` to clear stragglers.
   - In the demo, non-centering was the only change I tested (out of five) that fixed R-hat, ESS *and* the bias, in all 10 runs.
   - Adding `target_accept=0.95` then cleared the last few divergences.

A mild-looking R-hat can still come with badly wrong estimates. In the demo, 23 of 40 centered fits had R-hat between 1.01 and 1.05:

- At the default `target_accept` 0.8, all 11 such fits put only 2.7–11.5% of tau's posterior below 1. The exact answer is 20.5%.
- Across all 23, the share ranged from 2.7% to 23.8%, so the error can go either way.

---

## Step 1: triage (about 10 minutes, no refitting)

Save first, then run the skill's harness and the per-chain triage helper from this folder. Replace `sigma_group` / `mu` with your two flagged parameters.

```python
idata.to_netcdf("model_output.nc")   # save before any post-processing
```

```bash
python $SKILL/scripts/diagnose_model.py   --idata model_output.nc --output diagnostics.json
python $SKILL/scripts/check_diagnostics.py --diagnostics diagnostics.json
python triage.py --idata model_output.nc --var-names sigma_group mu
```

```python
import numpy as np
import arviz_plots as azp

# Scale parameters: look at them on the log scale, where a funnel's neck is visible
idata["posterior"]["log_sigma_group"] = np.log(idata["posterior"]["sigma_group"])
azp.plot_rank(idata, var_names=["log_sigma_group", "mu"])
azp.plot_pair(idata, var_names=["log_sigma_group", "mu", "group_effect"],
              coords={"group": [0]}, visuals={"divergence": True})
azp.plot_energy(idata)
```

`triage.py` prints one row per chain:

- divergences;
- **% of draws repeated from the previous draw** (100% means the chain is frozen);
- step size, tree depth, **E-BFMI**;
- **mean log-density**;
- per-chain ESS and mean.

It returns NaN ESS for a constant chain on purpose. ArviZ's single-chain ESS of a constant series is n (1000 here), which would make a frozen chain look like your *best* chain. Pooled ESS does catch it.

It also prints, per parameter, the **share of divergent draws in the bottom and top 10%** of the pooled posterior. About 0.10 each means scattered. It gives a binomial p-value, which is optimistic because divergences come in bursts, so compare `n_distinct` against `n_divergent`.

Also check **when** the chain got stuck. Stuck from draw 0 points to initialization or warmup; stuck mid-run points to geometry.

## Step 2: read the pattern

| What triage shows | Likely cause | Go to |
|---|---|---|
| Divergences pile up in the bottom 10% of a **scale parameter**. Funnel shape in the pair plot. Low E-BFMI (< 0.3). The other chains' log-scale traces stop at a floor. A stuck chain repeats its draws (up to 100%) at a small scale value, with a **higher** mean log-density than the others. | **Funnel** (centered hierarchy) | Fix A |
| The stuck chain moves normally (repeat rate like the others, no divergence cluster) but **in a different region**: its per-chain mean differs, often with a *lower* mean log-density. | **Multimodality**: label switching, or a genuinely multimodal posterior | Fix B |
| The two flagged parameters are strongly correlated in the pair plot. All chains drift slowly. Low ESS everywhere. Tree depth often saturated. | **Non-identifiability** (ridge), e.g. a global intercept plus unconstrained group intercepts | Fix C |
| The chain sits far out from draw 0 and never joins the others. | Initialization or warmup | Ladder rungs 2–4 |

Only the funnel row is demonstrated empirically below. The other rows are standard signatures, not tested here.

No single number catches every funnel case:

- **Frozen chain:** all its divergences sat at one point near the 14th percentile of tau, so the tail share read 0. The tell there was a 100% repeat rate.
- **Long runs that pass R-hat and ESS:** the tell was the tail share plus low E-BFMI.

## Step 3: fix, re-checking *all* diagnostics after each change

Stop at the first change that clears divergences **and** R-hat ≤ 1.01 **and** bulk/tail ESS ≥ 100 × chains. A drop in the divergence count alone is not success.

**Fix A: funnel (the most common case in hierarchical models)**

Centered (the problem):

```python
theta = pm.Normal("theta", mu, sigma_group, dims="group")
```

Non-centered: the same model, easier geometry for the sampler.

```python
theta_raw = pm.Normal("theta_raw", 0, 1, dims="group")
theta = pm.Deterministic("theta", mu + sigma_group * theta_raw, dims="group")
```

```python
rng = np.random.default_rng(sum(map(ord, "my-model-v2")))
with model:
    idata = pm.sample(nuts_sampler="nutpie",
                      nuts_sampler_kwargs={"low_rank_modified_mass_matrix": True},
                      target_accept=0.95, chains=4, random_seed=rng)
```

- **`target_accept`.** The skill's first divergence fix is raising `target_accept` (0.95, then 0.99). It counts as a fix only if R-hat and ESS clear too. On the demo's funnel they never did: in no centered fit at any `target_accept` did R-hat and ESS both pass. If divergences drop but R-hat or ESS stay bad, reparameterize.
- **Ladder order.** I went from `target_accept` straight to non-centering, as the skill's divergence-specific order allows. On the demo I also tested a different initializer and sampling longer (rungs 2–3). Neither helped (table below). I did not test Pathfinder warm-starts (rung 4).
- **Scale priors.** If the scale has a `HalfCauchy` or flat prior, consider a prior that keeps mass away from zero, e.g. `Gamma(2, …)` with a domain-chosen scale. That is a substantive choice: it *changes the model*, not just the sampling.
  - It removes the region near zero that the posterior may genuinely support. In the demo, the exact posterior puts 20% of its mass below tau = 1.
  - So justify it with domain knowledge and run a prior-sensitivity check (`psense_summary`).
  - I kept the prior fixed in the demo to isolate the parameterization effect.
- **Data-rich groups.** If groups have lots of data (50+ observations each), non-centering can lower ESS. Then use centered for those groups, or a mix.

**Fix B: multimodality.**
- Run more chains (e.g. 8) to see how many regions they settle in.
- For mixtures, add an identification constraint (ordered component means) or marginalize discrete latents.
- If the posterior really is multimodal, NUTS will not hop between modes: report that, or reconsider the model.
- Do *not* discard the odd chain.

**Fix C: non-identifiability.**
- Use `pm.ZeroSumNormal` for group offsets, or drop the redundant global term.
- Or merge the components that only appear together in the likelihood.

**If none of this clears it,** scope down: fit a reduced model to find the component that breaks sampling. Restructuring the model (rung 7 of the skill's ladder) changes what it *means*, so decide that consciously.

**Don't:**
- Delete the stuck chain.
- Thin.
- "Just run longer."
- Report intervals from this fit.

In the demo, deleting the stuck chain dropped R-hat from 1.41 to 1.04, about your 1.03, while P(tau < 1) moved from 0.31 to 0.09. The exact value is 0.205: **both** subsets were wrong. The stuck chain over-represented the funnel's neck, and the other three under-represented it.

---

## What I ran: synthetic demo (not your data)

**Setup**
- **Data:** synthetic, eight-schools style. J = 8 groups, one noisy estimate each with known SE 9–18, true between-group SD tau = 3.
- **Broken model:** centered hierarchy with a `HalfCauchy(5)` prior on tau.
- **Sampling:** nutpie with low-rank mass matrix, 4 chains × 1000 draws (the same 4000 as yours), PyMC 6.3.2, ArviZ 1.3.
- **Repeats:** each configuration ran on **10 seeds**, so no conclusion rests on one lucky run.
- **Ground truth:** mu and theta integrate out analytically, so 1-D quadrature gives the exact answer with no MCMC involved:
  - P(tau < 1 | y) = **0.205**;
  - exact 89% ETI of tau = [0.26, 9.16].

  The long non-centered reference run (4 × 10,000 draws) agrees: 0.203. An independent reviewer re-derived the quadrature and matched it to 1e-6.

| Configuration (10 seeds each) | Fits with 0 divergences | Fits with R-hat > 1.01 | Worst R-hat | Min ESS bulk/tail (tau) | P(tau<1): mean [range] | RMSE vs exact 0.205 |
|---|---|---|---|---|---|---|
| Centered, `target_accept` 0.8 | 0/10 | 10/10 | 1.56 | 7 / 4 | 0.124 [0.027, 0.314] | 0.122 |
| Centered, 0.8, diagonal mass matrix | 0/10 | 10/10 | 1.55 | 7 / 4 | 0.107 [0.037, 0.288] | 0.130 |
| Centered, 0.95 | 6/10 | 10/10 | 1.56 | 7 / 4 | 0.179 [0.123, 0.392] | 0.083 |
| Centered, 0.99 | **9/10** | **8/10** | 1.13 | 22 / 15 | 0.168 [0.106, 0.238] | 0.054 |
| Centered, PyMC NUTS `init="jitter+adapt_diag_grad"` | 0/10 | 10/10 | 1.55 | 7 / 4 | 0.091 [0.011, 0.293] | 0.139 |
| Centered, 3× warmup, 4× draws (4 × 4000) | 0/10 (median 0.17% divergent) | 6/10 | 1.045 | 70 / 31 | **0.086 [0.064, 0.112]** | 0.120 |
| **Non-centered**, 0.8 | 1/10 (0–4 each) | **0/10** | 1.003 | 1664 / 1552 | 0.210 [0.200, 0.222] | 0.009 |
| **Non-centered**, 0.95 | **10/10** | **0/10** | 1.005 | 1515 / 1262 | 0.209 [0.194, 0.223] | 0.009 |

What the table shows (all on this one synthetic model):

- **`target_accept` 0.99 hides the symptom.** Divergences vanished in 9 of 10 fits, but R-hat still failed in 8 of 10. The other 2 failed ESS (tau bulk ESS 146 and 199, below 400).
- **Running longer gave reproducible but biased estimates:** P(tau < 1) of 0.086, with a seed-to-seed SE of 0.006, against 0.205.
  - In 2 of 10 runs (seeds 1887 and 1891), R-hat ≤ 1.01 and bulk/tail ESS ≥ 400 held on *every* parameter. Divergences were only 0.06% and 0.11%, spread over all 4 chains. Yet P(tau < 1) was 0.066 and 0.064, about 3× too small.
  - The skill's harness rated both only "fair" (divergences plus low E-BFMI).
  - What gave them away: 2/3 of their divergences sat in tau's bottom 10% (binomial p ≈ 6e-5 and 1e-8, optimistic). That is why the tail share matters.
- **The low-rank mass matrix cut the divergence count** (median 5.5 vs 24) **but not R-hat.** As the skill notes, it does not fix funnels.
- **Of the changes tested, only non-centering fixed R-hat, ESS and the bias,** and only it brought RMSE down to Monte Carlo noise (0.009). At the default `target_accept`, 9 of 10 non-centered fits still had 1–4 stray divergences; 0.95 cleared them in all 10.
- **Why RMSE:** it is the column to read for accuracy. A mean-bias test alone can mislead. For example, the centered 0.95 row's *mean* is within about 1 SE of the truth even though R-hat failed in every run, because its errors go both ways.

**Two illustrative centered fits,** picked from the 10 seeds by stated rules:

- **Frozen**, the closest to your 47 divergences: 37 divergences, **all in chain 2**.
  - That chain repeated one draw 1000 times (acceptance 0), stuck at tau = 0.71 in the funnel's neck. Its mean log-density was −43, against −53 to −56 for the other chains: it sat in the high-density neck.
  - See `figures/centered_frozen_trace.png` (flat dotted line) and `centered_frozen_rank.png` (chain far outside the envelope).
  - R-hat was 1.53 for mu and 1.41 for tau, so this is a harsher version of your symptom.
- **Mild**, the closest to your R-hat: R-hat 1.03 on tau, 1 divergence, no chain visibly stuck.
  - The skill's harness rated it only "fair" (flags on tau, low E-BFMI in one chain, ESS 245 < 400). I override that to "fail": every chain has a floor near log tau ≈ −0.2 (`centered_mild_trace.png`).
  - Its 89% ETI for tau was [1.17, 10.4], against the exact [0.26, 9.16]. Its mu was fine: posterior mean 5.15, vs 5.10 for the fixed model.
- **Fixed** (non-centered, `target_accept` 0.95, same seed): the harness rated convergence "excellent" and LOO-PIT calibration "excellent" (p = 0.42 and 0.34). With only 8 observations that calibration check has little power.
  - Its 89% ETI for tau was [0.22, 8.98].
  - LOO Pareto-k is "fair" (0.5–0.7 for a few points), which is expected when each group has a single observation.

**Review:** an independent adversarial reviewer checked this answer.
- It confirmed every number against the saved outputs, the exact quadrature, and that every code snippet runs on this stack.
- It flagged overstated wording, the weak mean-percentile metric (since replaced by the tail share), tie handling, and missing log-density and E-BFMI checks. All are fixed here.

**Stack note:** on PyMC 6.3.2 with nutpie 0.16.11, `nuts_sampler_kwargs={"low_rank_modified_mass_matrix": True}` still works but emits two FutureWarnings. The PyMC 6 spelling `nuts={"adaptation": "low_rank"}` is silent.

## To make this specific to your model, send me

- the model code;
- which two parameters have R-hat 1.03;
- the `triage.py` output (per-chain table plus divergence tail shares);
- the pair plot of the log-scale parameter against one group effect, with divergences shown.

That is enough to tell which row of the Step 2 table you are in.

## Files (all in this folder)

- `answer.md`: this answer.
- `demo_model.py`: synthetic data, both parameterizations, fit summary.
- `demo_divergences.py`:
  - prior predictive check;
  - 10-seed sweep of 6 configurations plus the reference run;
  - illustrative fits, triage and plots.
- `ladder_rungs.py`: rung 2 (PyMC init) and rung 3 (sample longer) on 10 seeds.
- `exact_reference.py`: quadrature ground truth, and where the longer runs' divergences sit.
- `longer_pass_check.py`: the two long runs that pass R-hat and ESS but are biased, put through the skill's harness.
- `drop_chain_check.py`: what deleting the stuck chain does.
- `triage.py` and `test_triage.py`: per-chain triage and divergence tail-share helper, with 12 unit tests written test-first. Run them with `python -m pytest test_triage.py`.
- `results/`:
  - saved InferenceData (`*_inference_data.nc`);
  - harness outputs (`*_diagnostics.json`, `*_check_report.*`, `*_calibration.json`);
  - per-chain tables, sweep CSVs;
  - `exact_reference.json`, `longer_pass_check.json`, `drop_chain_check.json`.
- `results_log.txt`: console output of the main run.
- `figures/`: trace, rank, and pair-with-divergences plots for the frozen, mild and fixed fits; the PPC; and PIT-ECDF calibration plots.
