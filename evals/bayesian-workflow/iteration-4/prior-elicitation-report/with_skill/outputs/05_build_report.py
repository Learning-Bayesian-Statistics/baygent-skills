"""Step 5 - Build bp-drug-ancova/report.md from the saved JSON/CSV outputs.

Every number in the report is read from the analysis outputs (no hand transcription). The
main claims (direction, thresholds, convergence, calibration, prior robustness, PPC ranges,
model-comparison wording) are guarded by assertions: if a re-run on new data breaks one, this
script stops and names the sentence to rewrite. Purely visual statements (e.g. "the residual
plot shows no trend", "the chains overlap") cannot be asserted and must be re-read by hand.
"""

import json
import os

import arviz as az
import numpy as np
import pandas as pd

import bp_lib

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "bp-drug-ancova")


def load(name):
    with open(os.path.join(R, name)) as f:
        return json.load(f)


def m(x, d=1):
    """Format a number with a typographic minus sign."""
    s = f"{x:,.{d}f}"
    return s.replace("-", "−")


def sgn(x, d=1):
    """Signed number: +2.3 / −18.6."""
    return ("+" if x >= 0 else "") + m(x, d)


def iv(pair, d=2):
    return f"[{m(pair[0], d)}, {m(pair[1], d)}]"


def pct(p, d=0):
    return f"{100 * p:.{d}f}%"


key = load("key_results.json")
desc = load("data_description.json")
pri = load("priors.json")
ppc0 = load("prior_predictive_checks.json")
diag = load("diagnostics.json")
cal = load("calibration.json")
chk = load("check_report.json")
loo = load("loo.json")
ps = load("psense.json")
comm = load("prior_community.json")
cmpj = load("model_comparison.json")
tst = load("ppc_tstats.json")
SYN = bp_lib.is_synthetic()
truth = None
if SYN:
    with open(os.path.join(HERE, "data", "true_params.json")) as f:
        truth = json.load(f)
summ = pd.read_csv(os.path.join(R, "summary.csv"), index_col=0)
summ95 = pd.read_csv(os.path.join(R, "summary_95.csv"), index_col=0)
df = bp_lib.load_trial()

# residual SDs by arm (from the saved InferenceData)
idata = az.from_netcdf(os.path.join(R, "inference_data.nc"))
pp_mean = idata.posterior_predictive["sbp_post"].mean(("chain", "draw")).to_numpy()
resid = df["sbp_post"].to_numpy() - pp_mean
res_sd = {a: float(resid[df["treated"].to_numpy() == c].std(ddof=1)) for a, c in
          [("placebo", 0), ("drug", 1)]}
n_draws = int(idata.posterior.sizes["chain"] * idata.posterior.sizes["draw"])
n_below0 = int((idata.posterior["treatment_effect"] < 0).sum())

T = key["treatment_effect"]
C = key["controlled_below_140"]
K = key["checks"]
S = key["sampling"]
tp = pri["treatment_effect"]
dm = cmpj["data_models"]
lc = cmpj["loo_compare"]
prim, skep, vague = comm["elicited (primary)"], comm["skeptical"], comm["vague reference"]

# ----------------------------------------------------------------- guarded claims
assert T["P(effect<0)"] > 0.999, "rewrite: 'almost certainly lowers SBP'"
assert 0.5 < T["P(effect<-5)"] < 0.95, "rewrite: '>5 mmHg is probable but not certain'"
assert T["P(effect<-10)"] < 0.01, "rewrite: '>10 mmHg very unlikely'"
assert all(c["P(effect<0)"] > 0.999 for c in comm.values()), "rewrite: robustness claim"
assert all(not c["convergence_problems"] for c in comm.values())
assert all(not v["convergence_problems"] for v in dm.values())
assert ppc0["passes_10pct_rule"]
assert diag["convergence"]["all_ok"] and chk["convergence"]["rating"] == "excellent"
assert cal["pit_method"] == "loo_pit" and cal["assessment"]["well_calibrated"]
assert loo["n_k_above_good_k"] == 0
assert all(v["prior"] < 0.05 for v in ps.values()), "rewrite: 'low prior sensitivity'"
assert all(v["likelihood"] > 0.05 for v in ps.values()), "rewrite: 'likelihood-driven'"
ppp = [v["ppp_value"] for v in tst.values()]
assert all(0.05 < p < 0.95 for p in ppp), "rewrite: PPC assessment"
assert abs(lc["elicited (primary)"]["elpd_diff"]) < lc["elicited (primary)"]["dse"]
assert lc["change-score"]["elpd_diff"] < 0 and lc["change-score"]["p_worse"] > 0.8, \
    "rewrite: 'change-score probably predicts somewhat worse'"
for name, v in tst.items():  # "all observed values sit inside the replicated 89% ranges"
    assert v["replicated_89pct_ETI"][0] <= v["observed"] <= v["replicated_89pct_ETI"][1], name
assert all(v["P(effect<0)"] > 0.999 for v in dm.values()), "rewrite: 'all five agree'"
assert abs(dm["ANCOVA, SD by arm"]["mean"] - T["mean"]) < 0.2, "rewrite: 'leaves effect unchanged'"
assert dm["change-score"]["sd"] > T["sd"], "rewrite: 'slightly less precise'"
assert desc["drug"]["change_mean"] < 0 and desc["placebo"]["change_mean"] < 0, \
    "rewrite: 'BP fell in both arms'"
assert summ.loc["baseline_slope", "eti89_ub"] < 1, "rewrite: slope-below-1 sentence"
assert summ.loc["intercept", "eti89_lb"] > 0 and summ.loc["baseline_slope", "eti89_lb"] > 0
assert res_sd["placebo"] > res_sd["drug"], "rewrite: residual-spread sentence"
assert dm["ANCOVA, SD by arm"]["P(sd_drug<sd_placebo)"] > 0.5, "rewrite: SD-by-arm sentence"
assert K["parity_ok"]
if SYN:
    assert K["true_value_in_eti_89"], "rewrite: recovery sentence"
assert desc["missing_values"] == 0
assert summ["r_hat"].max() <= 1.01
assert n_below0 == n_draws, "rewrite: 'all posterior draws below zero'"
assert C["difference_eti_89"][0] > 0, "the 89% interval of the share difference must exclude 0"
DECISION_BAR = 0.8
meets = "would" if T["P(effect<-5)"] > DECISION_BAR else "would not"
rmax = float(summ["r_hat"].max())
nnt = C["nnt_from_mean_difference"]
nnt_lo, nnt_hi = C["nnt_eti_89"]
all_fits = {**comm, **dm}
eff_lo = min(abs(v["mean"]) for v in all_fits.values())
eff_hi = max(abs(v["mean"]) for v in all_fits.values())
p5_lo = min(v["P(effect<-5)"] for v in all_fits.values())
p5_hi = max(v["P(effect<-5)"] for v in all_fits.values())
sba = dm["ANCOVA, SD by arm"]
diag_txt = (f"ArviZ flags `{lc['elicited (primary)']['diag_diff']}`, so they are practically "
            "indistinguishable." if lc["elicited (primary)"]["diag_diff"] else
            "They are practically indistinguishable.")
pre_center = float(df["sbp_pre"].mean())
ab = lambda x: m(abs(x), 1)  # noqa: E731  magnitude of a reduction
pre_lo, pre_hi = float(df["sbp_pre"].min()), float(df["sbp_pre"].max())
from scipy import stats  # noqa: E402
prior_eti89 = stats.norm(*tp["params"]).ppf([0.055, 0.945])

if SYN:
    SMALLER = "smaller" if abs(T["mean"]) < abs(truth["treatment_effect"]) else "larger"
    NOTICE = f"""> **Data notice.** No trial data were supplied for this analysis. Every number below comes
> from a **realistic synthetic (simulated) dataset** of {desc['drug']['n']} drug and
> {desc['placebo']['n']} placebo patients, built to match the study description. The
> analysis code re-runs unchanged on the real trial file (same columns; see Limitations 1).
> The simulated true drug effect was {m(truth['treatment_effect'])} mmHg; this sample's
> estimate ({m(T['mean'])} mmHg) is {SMALLER} by chance (see Appendix, Validation checks).
> **Do not cite these numbers as trial results.**"""
    CAVEAT = "(1) the data are synthetic, and (2)"
    SOURCE = (f"Synthetic randomized, placebo-controlled trial (simulated; seed {truth['seed']}). "
              "File: `data/bp_trial_synthetic.csv`")
    ENROL = (f"Enrolment required a baseline SBP of {truth['enrol_lower']:.0f} to "
             f"<{truth['enrol_upper']:.0f} mmHg (observed {pre_lo:.1f}–{pre_hi:.1f}).")
    LIMIT1 = """1. **Synthetic data.** All numbers come from simulated patients, so nothing here is evidence
   about the real drug. *Resolve:* run `export BP_TRIAL_CSV=/path/to/trial.csv` (columns
   `patient_id, group, treated, sbp_pre, sbp_post`), then re-run steps 01–04, the three skill
   diagnostic scripts and `05_build_report.py` (or simply `./run_all.sh`). Step 01 then
   validates and describes the real file instead of simulating. Step 05 stops if a main claim
   (direction, thresholds, convergence, calibration, prior robustness, PPC ranges, model
   comparison) no longer holds; the purely visual sentences (residual plot, chain overlap)
   must be re-read by hand."""
    RECOVERY = f"""
* **Recovery of the simulated truth:** the data were generated with an average drug effect of
  {m(K['true_treatment_effect'])} mmHg. That value sits at the
  {100 * K['true_value_posterior_percentile']:.0f}th percentile of the posterior: inside the
  89% and 95% ETIs, but toward the edge. The raw data in this particular sample show a smaller
  effect (simple difference in mean change {m(desc['raw_difference_in_mean_change'])} mmHg),
  i.e. ordinary sampling variability with {desc['drug']['n']} patients per arm. The seed was
  fixed before fitting and not changed afterwards. The implied true baseline slope
  ({K['true_baseline_slope']:.3f}) is inside its 89% ETI
  {iv([summ.loc['baseline_slope', 'eti89_lb'], summ.loc['baseline_slope', 'eti89_ub']])}."""
    DATA_SEED_TXT = f'data `sum(map(ord, "bp-drug-trial-synthetic-data"))` = {truth["seed"]}; '
    assert abs(truth["treatment_effect"]) > 5, "rewrite OC_NOTE: true effect not above 5"
    OC_NOTE = (f" In this synthetic example the simulated true reduction is "
               f"{abs(truth['treatment_effect']):.0f} mmHg, above 5, and the sample gives "
               f"P(reduction > 5 mmHg) = {T['P(effect<-5)']:.2f}, so the example rule "
               f"{meets} have approved a drug whose true reduction exceeds 5 mmHg. Simulation "
               "shows how often that happens at the planned sample size.")
else:
    OC_NOTE = ""
    NOTICE = f"> **Data:** `{bp_lib.data_path()}`"
    CAVEAT = "(1) the causal reading relies on proper randomization and blinding, and (2)"
    SOURCE = f"Randomized, placebo-controlled trial. File: `{bp_lib.data_path()}`"
    ENROL = f"Baseline SBP ranged from {pre_lo:.0f} to {pre_hi:.0f} mmHg."
    LIMIT1 = "1. **(Real data)** Review the threats below against the actual trial conduct."
    RECOVERY = ""
    DATA_SEED_TXT = ""

report = f"""# Effect of the New Drug on Systolic Blood Pressure — Bayesian Analysis Report

{NOTICE}

## Executive Summary

Patients on the drug ended the study with systolic blood pressure (SBP) about
**{ab(T['mean'])} mmHg lower** than comparable placebo patients. "Comparable" means patients
who started at the same baseline. There is an 89% probability that the true average reduction
lies between **{ab(T['eti_89'][1])} and {ab(T['eti_89'][0])} mmHg** (95% probability:
{ab(T['eti_95'][1])} to {ab(T['eti_95'][0])} mmHg).

* **Does it lower blood pressure?** Almost certainly. The probability is above 99.9%, i.e.
  more than 999 in 1000.
* **Is the reduction larger than 5 mmHg?** Probably, but not certainly:
  {T['P(effect<-5)_words']}.
* **Is it larger than 10 mmHg?** Very unlikely: {T['P(effect<-10)_words']}.

The direction and rough size of the effect hold whether we start from our own expectations,
from a deliberately skeptical position ("the drug probably does nothing"), or from almost no
prior assumption.
The skeptical starting point lowers the chance of a reduction above 5 mmHg from
{round(100 * prim['P(effect<-5)'])} to {round(100 * skep['P(effect<-5)'])} in 100. The most
important caveats are that {CAVEAT} the analysis covers efficacy
only (one follow-up reading), not safety.

### Key numbers for the board

| Question | Answer (primary analysis) |
|---|---|
| Average SBP reduction vs placebo | {ab(T['mean'])} mmHg |
| Plausible range (89% equal-tailed credible interval) | {ab(T['eti_89'][1])} to {ab(T['eti_89'][0])} mmHg lower |
| Plausible range (95% equal-tailed credible interval) | {ab(T['eti_95'][1])} to {ab(T['eti_95'][0])} mmHg lower |
| Probability the drug lowers SBP at all | > 99.9% (more than 999 in 1000) |
| Probability the reduction exceeds 5 mmHg | {pct(T['P(effect<-5)'])} ({T['P(effect<-5)_words']}) |
| Probability the reduction exceeds 10 mmHg | {pct(T['P(effect<-10)'], 1)} ({T['P(effect<-10)_words']}) |
| Expected share of patients with follow-up reading < 140 mmHg | drug {pct(C['drug_mean'])} vs placebo {pct(C['placebo_mean'])} (difference {100 * C['difference_mean']:.0f} percentage points, 89% equal-tailed interval {100 * C['difference_eti_89'][0]:.0f} to {100 * C['difference_eti_89'][1]:.0f}) |
| Patients treated per one extra patient below 140 mmHg | about {nnt:.0f} (89% equal-tailed interval {nnt_lo:.1f} to {nnt_hi:.1f}; {min(v['nnt_from_mean_difference'] for v in all_fits.values()):.1f}–{max(v['nnt_from_mean_difference'] for v in all_fits.values()):.1f} as point estimates across the five model versions) |
| Same direction under a skeptical prior? | Yes: {ab(skep['mean'])} mmHg reduction, > 99.9% probability it lowers SBP at all |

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
   the drug lowers blood pressure was {pct(tp['prior_P(effect<0)'])}.
3. **Sanity-checking those beliefs.** Before using the trial measurements, we simulated
   1,000 fake trials from our assumptions. Only {pct(ppc0['share_implausible_total'], 2)}
   of simulated readings were physiologically implausible (below 80 or above 220 mmHg), so our
   starting assumptions are sensible.
4. **Learning from the data.** We combined the prior with the {len(df)} patients'
   measurements to get the **posterior**: our updated, data-informed belief about the drug
   effect. With {len(df)} patients the data dominate: compared with an almost-flat prior,
   ours moves the estimate by about {abs(prim['mean'] - vague['mean']):.1f} mmHg. A skeptic's
   prior moves our estimate by about {abs(prim['mean'] - skep['mean']):.1f} mmHg and lowers the chance
   of a reduction above 5 mmHg from {round(100 * prim['P(effect<-5)'])} to
   {round(100 * skep['P(effect<-5)'])} in 100.
5. **Checking the model.** We confirmed the computation worked and that data simulated from
   the fitted model look like the observed data, and we found no sign that the model's
   prediction ranges are too narrow or too wide.
6. **Stress-testing.** We re-ran the analysis with a skeptical prior, a nearly assumption-free
   prior, and two alternative model structures. All five versions agree the drug lowers SBP,
   by about {eff_lo:.1f}–{eff_hi:.1f} mmHg. They differ on how likely the reduction exceeds
   5 mmHg ({round(100 * p5_lo)}–{round(100 * p5_hi)} in 100).

Unlike a p-value, which only tells us how surprising data at least this extreme would be if the
drug did nothing, a Bayesian credible interval answers the board's question directly: given the
data and our prior, where is the drug effect likely to be, and how likely is it to exceed a
clinically meaningful size?

## Data and Question

| | |
|---|---|
| Source | {SOURCE} |
| Sample size | {len(df)} patients ({desc['drug']['n']} drug, {desc['placebo']['n']} placebo), one baseline and one follow-up reading each |
| Key variables | `sbp_pre`: systolic BP at baseline (mmHg); `sbp_post`: systolic BP at follow-up (mmHg); `treated`: 1 = drug, 0 = placebo |
| Question | By how much does the drug change average follow-up systolic BP compared with placebo, for patients with the same baseline BP? |

![Data overview](data_overview.png)

{ENROL} The two arms started at almost the same level: mean baseline
{desc['drug']['sbp_pre_mean']} mmHg (drug) vs {desc['placebo']['sbp_pre_mean']} mmHg
(placebo). No values are missing. Blood pressure fell in **both** arms:
{m(desc['drug']['change_mean'])} mmHg on the drug and {m(desc['placebo']['change_mean'])} mmHg
on placebo (mean change). The placebo fall is expected, from regression to the mean (patients
were enrolled because their reading was high) plus placebo/attention effects. This is why the
drug arm's own drop overstates the drug's effect, and why the comparison with placebo is
essential. The simple difference in mean change is {m(desc['raw_difference_in_mean_change'])}
mmHg. The model below refines this by adjusting for each patient's baseline. Baseline and
follow-up readings correlate at {desc['pre_post_correlation']}.

## Model Specification

![Model graph](model_graph.png)

The model graph shows the directed structure of the generative process. Plates indicate replicated structure (e.g., over observations or groups). Shaded nodes are observed; unshaded nodes are latent parameters or hyperparameters with priors.

**Generative story.** Each patient arrives with a baseline reading. Their expected
follow-up reading equals a common level (`intercept`), plus a fraction (`baseline_slope`) of
how far their baseline sits above or below the trial average ({pre_center:.1f} mmHg), plus
the drug effect (`treatment_effect`) if they were randomized to the drug. The observed
follow-up reading scatters around that expectation with a bell-shaped spread of size `sigma`.
This is the Bayesian version of the standard pre/post trial analysis (ANCOVA). It is usually
more precise than comparing raw changes. (In both, the placebo comparison is what removes
regression to the mean.)

| Parameter | Prior | Justification |
|-----------|-------|---------------|
| `treatment_effect` (mmHg) | Normal({m(tp['params'][0])}, {tp['params'][1]:.2f}) | Elicited from the team's knowledge that similar drugs give effects "anywhere from −20 to +5 mmHg". PreliZ maximum-entropy elicitation puts exactly {pct(tp['mass_in_range'])} of the prior probability in [−20, +5]. Implied prior probabilities: benefit {pct(tp['prior_P(effect<0)'])}; reduction > 5 mmHg {pct(tp['prior_P(effect<-5)'])}. |
| `intercept` (mmHg) | Normal({pri['intercept']['params'][0]:.0f}, {pri['intercept']['params'][1]:.1f}) | Expected follow-up SBP of a placebo patient at the average baseline. Patients enrolled at 140 to <180 mmHg should remain around 120–170 mmHg (95% of prior mass). |
| `baseline_slope` | Normal({pri['baseline_slope']['params'][0]:.2f}, {pri['baseline_slope']['params'][1]:.2f}) | Repeated SBP readings correlate about 0.5–0.8, and some regression to the mean is expected, so 95% of prior mass is in [0.1, 1.1]. |
| `sigma` (mmHg) | Gamma({pri['sigma']['params'][0]:.2f}, rate {pri['sigma']['params'][1]:.3f}) | Patient-level scatter (visit-to-visit variability plus differences in response). Typically about 8–12 mmHg, so 95% of prior mass is in [4, 20] (prior mean {pri['sigma']['params'][0] / pri['sigma']['params'][1]:.1f}). Gamma keeps it positive and away from zero. |

![Prior elicitation](prior_elicitation.png)

**How "−20 to +5 mmHg" became a prior.** The statement was read as "we would be surprised
(1 in 20) to see an effect outside −20 to +5 mmHg". Among all bell-shaped (Normal)
distributions with 95% of their probability in that range, PreliZ picks the least
committal one (maximum entropy). That is a Normal centred at the midpoint,
{m(tp['params'][0])} mmHg, with standard deviation {tp['params'][1]:.2f} mmHg. The same recipe
was used for every parameter, so each prior is a documented translation of a plain-language
statement. The dotted red curve shows the skeptical alternative used in the sensitivity
analysis.

## Prior Predictive Check

![Prior predictive](prior_predictive.png)

The prior predictive distribution shows the data the model would generate before seeing any observations, using only the priors. Plausible Bayesian models produce prior predictive samples that span — but do not wildly exceed — the range of the observed data. Tightly bunched priors that exclude the observed range indicate priors that are too narrow; priors that produce wildly implausible values (e.g., negative blood pressure, billion-dollar daily revenue) indicate priors that are too wide and should be tightened before sampling.

**Assessment:** The priors generate follow-up readings mostly between
{ppc0['sim_sbp_1st_99th_percentile'][0]:.0f} and {ppc0['sim_sbp_1st_99th_percentile'][1]:.0f}
mmHg (1st–99th percentile), comfortably spanning the observed
{ppc0['observed_sbp_post_range'][0]:.0f}–{ppc0['observed_sbp_post_range'][1]:.0f} mmHg without
being bunched around it. Only {pct(ppc0['share_implausible_total'], 2)} of simulated readings
fall below 80 or above 220 mmHg, far under the 10% threshold for tightening. The implied
drug-minus-placebo difference in simulated trials ranges from about
{sgn(ppc0['sim_arm_difference_89pct_ETI'][0])} to {sgn(ppc0['sim_arm_difference_89pct_ETI'][1])}
mmHg (89% equal-tailed interval), consistent with the prior's own 89% equal-tailed interval
for the drug effect ({sgn(prior_eti89[0])} to {sgn(prior_eti89[1])} mmHg). The priors were not revised after
this check.

## Sampling and Convergence

| Diagnostic | Value | Threshold | Status |
|------------|-------|-----------|--------|
| Max R-hat | {rmax:.3f} | ≤ 1.01 | ✓ |
| Min ESS (bulk) | {diag['convergence']['ess_bulk']['min']:,.0f} | ≥ 100 × n_chains (= {diag['convergence']['ess_bulk']['threshold']}) | ✓ |
| Min ESS (tail) | {diag['convergence']['ess_tail']['min']:,.0f} | ≥ 100 × n_chains (= {diag['convergence']['ess_tail']['threshold']}) | ✓ |
| Divergences | {diag['convergence']['divergences']['count']} | 0 (or near zero) | ✓ |

![Trace](trace.png)

![Rank](rank.png)

Rank-vline trace plots check chain mixing. Well-mixed chains show overlapping rank distributions across chains — the vertical lines (one per chain) sit close to the uniform expectation. Visible separation between chains, monotone drift, or stuck chains indicate non-convergence and the posterior should not be interpreted.

**Assessment:** The diagnostics harness rates convergence **{chk['convergence']['rating']}**:
"{chk['summary']['convergence']}" There was no tree-depth saturation and E-BFMI was
satisfactory in all chains. Visually, the {S['chains']} chains overlap in the trace and rank
plots. (The harness flags R-hat as passing but did not record its maximum. The {rmax:.3f}
above comes from the `azs.summary` cross-check.)

## Posterior

![Forest](forest.png)

The forest plot shows posterior medians (points) and credible intervals (lines) for the parameters of interest. Wide intervals indicate parameters the data are only weakly informative for; narrow intervals concentrated away from zero indicate strong evidence in a direction.

*Here the forest plot shows the drug effect under the primary analysis (top) and the four
robustness analyses. Thick lines are 50% and thin lines 89% equal-tailed intervals; the dots
are posterior means (the arviz-plots default), not medians.*

| Parameter | Mean | SD | 89% ETI | P(>0) |
|-----------|------|----|---------|-------|
| `treatment_effect` (mmHg) | {m(summ.loc['treatment_effect', 'mean'], 2)} | {summ.loc['treatment_effect', 'sd']:.2f} | {iv(T['eti_89'])} | < 0.001 |
| `intercept` (mmHg) | {summ.loc['intercept', 'mean']:.2f} | {summ.loc['intercept', 'sd']:.2f} | {iv([summ.loc['intercept', 'eti89_lb'], summ.loc['intercept', 'eti89_ub']])} | 1.00 (not informative) |
| `baseline_slope` | {summ.loc['baseline_slope', 'mean']:.2f} | {summ.loc['baseline_slope', 'sd']:.2f} | {iv([summ.loc['baseline_slope', 'eti89_lb'], summ.loc['baseline_slope', 'eti89_ub']])} | 1.00 |
| `sigma` (mmHg) | {summ.loc['sigma', 'mean']:.2f} | {summ.loc['sigma', 'sd']:.2f} | {iv([summ.loc['sigma', 'eti89_lb'], summ.loc['sigma', 'eti89_ub']])} | positive by definition |

ETI = equal-tailed interval: the central range holding 89% of the plausible values, with
5.5% cut from each tail. 89% is ArviZ's default and has no special status. The 95% ETI for
the drug effect, given for comparability with conventional trial reports, is
{iv(T['eti_95'])}.

![Drug effect posterior](posterior_treatment_effect.png)

![Prior vs posterior](prior_posterior.png)

*Prior (blue) and posterior (orange) for each parameter. The data narrowed every belief
sharply. For the drug effect, the prior's ±{1.96 * tp['params'][1]:.1f} mmHg uncertainty
shrank to about ±{1.96 * T['sd']:.1f} mmHg (both ±1.96 SD, a normal approximation to a 95%
interval).*

**Substantive interpretation.** The drug lowers average follow-up systolic BP by about
{ab(T['mean'])} mmHg relative to placebo, for patients with the same baseline. The direction of
the effect is essentially certain: all {n_draws:,} posterior draws are below zero. The
magnitude is moderately uncertain. Reductions between about {ab(T['eti_89'][1])} and
{ab(T['eti_89'][0])} mmHg are all plausible, so whether the effect clears a 5 mmHg benchmark
has a probability of {pct(T['P(effect<-5)'])}, not near-certainty. Translated into patients:
if everyone in a group like this trial took the drug, the model expects about
{pct(C['drug_mean'])} to have a follow-up reading below 140 mmHg (89% equal-tailed interval
{pct(C['drug_eti_89'][0])}–{pct(C['drug_eti_89'][1])}). On placebo it would be about
{pct(C['placebo_mean'])} (89% equal-tailed interval
{pct(C['placebo_eti_89'][0])}–{pct(C['placebo_eti_89'][1])}). That is roughly one extra
patient below 140 mmHg for every {nnt:.0f} treated (89% equal-tailed interval {nnt_lo:.1f} to
{nnt_hi:.1f}). These shares are expected probabilities averaged over the trial's baseline
values, not simulated single readings, so they do not depend on how a patient's two
hypothetical readings (on drug vs on placebo) would correlate, which the data cannot reveal.
The baseline slope of {summ.loc['baseline_slope', 'mean']:.2f} (below 1) shows follow-up
readings only partly track baseline. Adjusting for baseline (ANCOVA) is more precise than
analysing raw changes; the placebo comparison is what removes regression to the mean.

## Posterior Predictive Check

![Posterior predictive](posterior_predictive.png)

The posterior predictive distribution shows what the fitted model implies the data should look like. A well-fitting model produces replicated samples that closely overlap the observed data across the full range. Systematic discrepancies — the model under-predicts the tails, misses a mode, or over-disperses — indicate model misspecification and should be addressed before drawing conclusions.

**Assessment:** The replicated datasets (blue) overlap the observed follow-up readings (black)
across the whole range. Targeted checks in `ppc_tstats.json` cover each arm's mean, SD and share
of readings below 140 mmHg (observed: drug {pct(tst['share_below_140_drug']['observed'])},
placebo {pct(tst['share_below_140_placebo']['observed'])}), plus the overall minimum and
maximum. All observed values sit inside the replicated 89% equal-tailed ranges, with
posterior predictive p-values between {min(ppp):.2f} and {max(ppp):.2f} (values near 0 or 1
would signal misfit). The residual plot shows no trend with baseline. The placebo arm's
residuals are somewhat more spread out than the drug arm's (SD {res_sd['placebo']:.1f} vs
{res_sd['drug']:.1f} mmHg). A model with a separate spread per arm was therefore fitted (see
Model Comparison). It leaves the average drug effect unchanged ({m(sba['mean'], 2)} vs
{m(T['mean'], 2)} mmHg). It does put {pct(sba['P(sd_drug<sd_placebo)'])} probability on a
smaller spread in the drug arm. That lowers the expected extra share below 140 mmHg from about
{100 * C['difference_mean']:.0f} to {100 * sba['share_below_140_difference_mean']:.0f}
percentage points (about {sba['nnt_from_mean_difference']:.0f} rather than {nnt:.0f} treated
per extra patient).

![Residuals](residuals.png)

## Calibration

![PIT ECDF](pit_ecdf.png)

The PIT-ECDF plot tests whether the model's predictive distribution is calibrated. It shows the ECDF of the PIT values minus the uniform CDF (ΔECDF); a calibrated model stays near zero, and the annotation gives the `pot_c` p-value. Above zero then below means intervals that are too narrow (over-confident); below then above means too wide (under-confident); a one-sided bulge means location bias. Say whether these are LOO-PIT or in-sample PPC-PIT values (`pit_method` in `calibration.json`); for discrete outcomes, note that the PIT is randomized.

![Coverage](pit_coverage.png)

The coverage plot asks the same question in coverage units: do nominal central predictive intervals (50%, 80%, 95%) contain that fraction of the observations? Above zero, intervals cover more than nominal (under-confident); below zero, less (over-confident).

**Assessment:** The harness rates calibration **{chk['calibration']['rating']}
({chk['calibration']['diagnosis']})**. These are **LOO-PIT** values (`pit_method` =
`{cal['pit_method']}`): each patient is predicted by a model that did not see that patient. The
`pot_c` uniformity test gives p = {cal['assessment']['pit_p_value']:.2f} (PIT) and
p = {cal['assessment']['coverage_p_value']:.2f} (coverage) at significance level
{cal['assessment']['significance_level']}, so no departure is detected. The mean coverage
deviation is {cal['assessment']['mean_coverage_deviation']:.3f}. LOO is reliable here: the
largest Pareto k is {loo['max_pareto_k']:.2f}, well below the {loo['good_k']} threshold. A
passed check means this test found no miscalibration of the predictions overall. It does not
prove calibration within every subgroup.

## Model Comparison

| Model | ELPD | SE | ΔELPD | Weight |
|-------|------|----|-------|--------|
| ANCOVA, separate spread per arm | {m(lc['ANCOVA, SD by arm']['elpd'], 2)} | {lc['ANCOVA, SD by arm']['se']:.2f} | {lc['ANCOVA, SD by arm']['elpd_diff']:.2f} | {lc['ANCOVA, SD by arm']['weight']:.2f} |
| ANCOVA, shared spread (**primary**) | {m(lc['elicited (primary)']['elpd'], 2)} | {lc['elicited (primary)']['se']:.2f} | {m(lc['elicited (primary)']['elpd_diff'], 2)} (dse {lc['elicited (primary)']['dse']:.2f}) | {lc['elicited (primary)']['weight']:.2f} |
| Change-score (baseline slope fixed at 1) | {m(lc['change-score']['elpd'], 2)} | {lc['change-score']['se']:.2f} | {m(lc['change-score']['elpd_diff'], 2)} (dse {lc['change-score']['dse']:.2f}) | {lc['change-score']['weight']:.2f} |

**Assessment:** The two ANCOVA versions predict equally well: the difference of
{abs(lc['elicited (primary)']['elpd_diff']):.2f} is far smaller than its standard error of
{lc['elicited (primary)']['dse']:.2f}, and `p_worse` = {lc['elicited (primary)']['p_worse']:.2f}.
{diag_txt} We keep the simpler shared-spread model, designated as primary before the
alternatives were fitted. The
separate-spread model gives the same drug effect: {m(dm['ANCOVA, SD by arm']['mean'], 2)} mmHg,
89% ETI {iv(dm['ANCOVA, SD by arm']['eti_89'])}. The change-score model, i.e. the "just compare
before/after differences" analysis, probably predicts somewhat worse (ΔELPD
{m(lc['change-score']['elpd_diff'], 2)} ± {lc['change-score']['dse']:.2f}, `p_worse` =
{lc['change-score']['p_worse']:.2f}). Its estimate is similar
({m(dm['change-score']['mean'], 2)} mmHg, {iv(dm['change-score']['eti_89'])}) but slightly less
precise. Stacking weights describe the best predictive mix, not the probability that a model is
"true".

## Prior Sensitivity

![Prior sensitivity](psense.png)

| Parameter | Prior CJS | Likelihood CJS | Diagnostic |
|-----------|-----------|----------------|------------|
""" + "".join(
    f"| `{p}` | {ps[p]['prior']:.3f} | {ps[p]['likelihood']:.3f} | Low prior sensitivity; data-driven ✓ |\n"
    for p in ["treatment_effect", "intercept", "baseline_slope", "sigma"]
) + f"""
Beyond these small perturbations (power-scaling), we also re-ran the whole analysis under
genuinely different priors for the drug effect (a "community of priors"):

| Prior on the drug effect | Who might hold it | Mean effect | 89% ETI | P(lowers SBP) | P(reduction > 5 mmHg) |
|---|---|---|---|---|---|
| {prim['prior_on_treatment_effect'].replace('-', '−')}, **elicited (primary)** | The team, based on similar drugs | {m(prim['mean'], 2)} | {iv(prim['eti_89'])} | > 0.999 | {prim['P(effect<-5)']:.2f} |
| {skep['prior_on_treatment_effect']}, **skeptical** | A doubter: centred on no effect, only 5% chance of a reduction > 10 mmHg | {m(skep['mean'], 2)} | {iv(skep['eti_89'])} | > 0.999 | {skep['P(effect<-5)']:.2f} |
| {vague['prior_on_treatment_effect']}, **vague reference** | Someone with no prior view | {m(vague['mean'], 2)} | {iv(vague['eti_89'])} | > 0.999 | {vague['P(effect<-5)']:.2f} |

**Assessment:** The harness rates prior sensitivity **{chk['psense']['rating']}** (no
parameter flagged; every prior CJS is below 0.05). Every likelihood CJS exceeds 0.05, the
"likelihood-driven" pattern: the data, not the prior, determine the answer. Under all three
priors, the drug almost certainly lowers blood pressure, by roughly
{min(abs(v['mean']) for v in comm.values()):.1f}–{max(abs(v['mean']) for v in comm.values()):.1f} mmHg. The one conclusion that moves with the prior is how confidently the effect exceeds
5 mmHg: {pct(skep['P(effect<-5)'])} (skeptical) to {pct(prim['P(effect<-5)'])} (elicited).
The board should treat "exceeds 5 mmHg" as likely, not established.

## Limitations and Threats

This section is mandatory. Rank threats by severity. For each: state the assumption that might be violated, the direction of bias if violated, and what additional data or design would resolve the threat.

{LIMIT1}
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
5. **Generalizability and heterogeneity.** Only patients with baseline SBP {pre_lo:.1f}–{pre_hi:.1f} mmHg were
   included, and the model assumes the same average effect for everyone. The effect may differ
   in severe hypertension or in subgroups. *Resolve:* pre-specified interaction terms (e.g. drug
   × baseline, drug × age) with shrinkage priors.
6. **Efficacy only.** No adverse events, adherence or hard outcomes (stroke, heart attack) are
   analysed. A benefit–risk decision needs them.
7. **Normal scatter with one shared spread.** The checks did not detect a violation, and the
   separate-spread and change-score models give the same average drug effect. The
   separate-spread model does favour a smaller spread in the drug arm
   ({pct(sba['P(sd_drug<sd_placebo)'])} probability), which changes the "share below 140 mmHg"
   translation (about {sba['nnt_from_mean_difference']:.0f} instead of {nnt:.0f} treated per
   extra patient). Here the drug effect estimate is barely affected
   ({m(sba['mean'], 2)} vs {m(T['mean'], 2)} mmHg; SD {sba['sd']:.2f} vs {T['sd']:.2f}), helped by
   the balanced arms, but patient-level predictions are. *Resolve:* more data, or report both
   versions.

## Suggested Next Steps

The diagnostics harness (`check_report.json`) reports: *"{chk['next_steps'][0]}"* Tailored
to this analysis:

1. **Run the identical pipeline on the real trial data.** The primary model, priors and
   decision quantities are all written down here. Freezing and dating this document before the
   real data are analysed would make it a pre-specified analysis plan.
2. **Agree a decision rule with the clinical team before unblinding**, e.g. "recommend if
   P(reduction > 5 mmHg) > {DECISION_BAR}". Today's {T['P(effect<-5)']:.2f} {meets} meet that
   bar, so the threshold matters. Before adopting a rule, simulate its operating
   characteristics: how often it would approve a drug of a given true effect.{OC_NOTE}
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
  given the model and data. "89% ETI {iv(T['eti_89'])}" means an 89% probability that the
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
""" + "".join(
    f"| {p} | {m(r['mean'], 3)} | {r['sd']:.3f} | {m(r['eti89_lb'], 3)} | {m(r['eti89_ub'], 3)} "
    f"| {r['ess_bulk']:,.0f} | {r['ess_tail']:,.0f} | {r['r_hat']:.3f} | {r['mcse_mean']:.3f} |\n"
    for p, r in summ.iterrows()
) + "\n95% ETIs (`summary_95.csv`): " + "; ".join(
    f"{p} {iv([r['eti95_lb'], r['eti95_ub']], 3)}" for p, r in summ95.iterrows()
) + f""".

### Model in equations

For patient *i* = 1…{len(df)}, with `pre_c_i` = baseline SBP minus {pre_center:.2f} mmHg (the
trial mean) and `drug_i` ∈ {{0, 1}}:

```
sbp_post_i ~ Normal(mu_i, sigma)
mu_i = intercept + baseline_slope * pre_c_i + treatment_effect * drug_i
treatment_effect ~ Normal({tp['params'][0]}, {tp['params'][1]})
intercept        ~ Normal({pri['intercept']['params'][0]}, {pri['intercept']['params'][1]})
baseline_slope   ~ Normal({pri['baseline_slope']['params'][0]}, {pri['baseline_slope']['params'][1]})
sigma            ~ Gamma(alpha = {pri['sigma']['params'][0]}, beta = {pri['sigma']['params'][1]})
```

### Validation checks

* **Parity with classical ANCOVA:** least-squares estimate {m(K['ols_treatment_effect'], 2)}
  mmHg (SE {K['ols_se']:.2f}) vs posterior mean {m(T['mean'], 2)} mmHg (difference
  {m(K['posterior_minus_ols'], 2)}). Expected: with {len(df)} patients the prior adds very
  little.{RECOVERY}
* **Unit tests:** `test_bp_lib.py` (data simulation, prior elicitation mass, sign conventions,
  per-arm variance indexing, summary helpers), all passing.

### Reproducibility

| Item | Value |
|---|---|
| Software | PyMC {S['versions']['pymc']}, nutpie {S['versions']['nutpie']}, arviz-stats {S['versions']['arviz_stats']}, arviz-plots {S['versions']['arviz_plots']}, PreliZ {S['versions']['preliz']} |
| Sampler | nutpie NUTS with low-rank-modified mass-matrix adaptation; {S['chains']} chains × {S['draws_per_chain']:,} draws after {S['tune']:,} tuning steps |
| Seeds | {DATA_SEED_TXT}primary model `sum(map(ord, "bp-drug-ancova-v1"))` = {S['random_seed']}; skeptical {skep['seed']}, vague {vague['seed']}, change-score {dm['change-score']['seed']}, separate-spread {dm['ANCOVA, SD by arm']['seed']} |
| Code | `01_simulate_data.py` → `02_elicit_priors.py` → `03_fit_model.py` → `04_sensitivity_and_comparison.py` → skill scripts `diagnose_model.py`, `calibration_check.py`, `check_diagnostics.py` → `05_build_report.py` |
| Re-runs | Re-running `03_fit_model.py` and `04_sensitivity_and_comparison.py` reproduced `key_results.json` and `prior_community.json` exactly |

### Technical notes

* The calibration verdict uses the skill's `calibration_check.py` (LOO-PIT, `pot_c` test,
  α = {cal['assessment']['significance_level']}). Diagnostics come from `diagnose_model.py` +
  `check_diagnostics.py`. Their JSON outputs are in this folder.
* `azp.plot_prior_posterior` (arviz-plots {S['versions']['arviz_plots']}) drew this unimodal,
  Gaussian posterior (skew ≈ 0, excess kurtosis ≈ 0) with a spurious double peak. The
  prior-vs-posterior figure is therefore built from two `azp.plot_dist` calls.
* On PyMC {S['versions']['pymc']} the call `nuts_sampler_kwargs={{"low_rank_modified_mass_matrix": True}}`
  works but emits FutureWarnings (the PyMC 6 spelling is `nuts={{"adaptation": "low_rank"}}`).
  The former was kept because it also runs on PyMC 5.
* A one-off pytensor `RuntimeWarning: invalid value encountered in divide` during posterior
  predictive sampling comes from a debug-message formatter, not from the model. It does not
  affect results.
"""

with open(os.path.join(R, "report.md"), "w") as f:
    f.write(report)
print(f"wrote {os.path.join(R, 'report.md')} ({len(report.splitlines())} lines)")
