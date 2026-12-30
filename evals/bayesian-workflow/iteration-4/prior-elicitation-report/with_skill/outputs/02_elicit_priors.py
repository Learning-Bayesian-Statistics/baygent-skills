"""Step 2 - Turn domain knowledge into priors with PreliZ (maximum-entropy elicitation).

The idea: instead of guessing distribution parameters, state a RANGE you believe in and how
sure you are ("95% sure it's between a and b"). PreliZ then finds the least-committal
(maximum-entropy) distribution of the chosen family that matches that statement.

Writes:
    bp-drug-ancova/priors.json
    bp-drug-ancova/prior_elicitation.png
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import preliz as pz
from scipy import stats

import bp_lib

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "bp-drug-ancova")
MASS = 0.95  # "I'd be surprised (1 in 20) to see a value outside this range"

elicitation = {
    # Treatment effect = average difference in follow-up SBP, drug minus placebo, for
    # patients with the same baseline. The user's input: "anywhere from -20 to +5 mmHg
    # based on similar drugs". We read that as a 95% range. Normal is the natural choice
    # for an unbounded location parameter.
    "treatment_effect": {
        "family": "Normal",
        "range": [-20, 5],
        "why": "User's knowledge from similar drugs: effect between -20 and +5 mmHg.",
    },
    # Intercept = expected follow-up SBP of a PLACEBO patient with the trial's average
    # baseline. Enrolled patients are hypertensive (~140-180 at baseline); at follow-up a
    # placebo patient is expected to remain roughly in the 120-170 band.
    "intercept": {
        "family": "Normal",
        "range": [120, 170],
        "why": "Placebo patients enrolled at 140-180 mmHg should stay around 120-170 mmHg.",
    },
    # Baseline slope = how much 1 mmHg higher baseline predicts at follow-up. Repeated SBP
    # readings correlate ~0.5-0.8, and some regression to the mean is expected, so the
    # slope should lie between ~0.1 and ~1.1.
    "baseline_slope": {
        "family": "Normal",
        "range": [0.1, 1.1],
        "why": "Repeated SBP readings correlate ~0.5-0.8; slope below 1 = regression to mean.",
    },
    # sigma = patient-level scatter around the prediction (visit-to-visit variability plus
    # differences in response). Typical within-person SBP variability is ~8-12 mmHg; we
    # allow 4-20. Gamma keeps sigma positive and its mode away from zero.
    "sigma": {
        "family": "Gamma",
        "range": [4, 20],
        "why": "Visit-to-visit SBP variability is typically ~8-12 mmHg; allow 4-20.",
    },
}

priors = {}
for name, spec in elicitation.items():
    lo, hi = spec["range"]
    if spec["family"] == "Normal":
        mu, sd = bp_lib.normal_from_range(lo, hi, MASS)
        params = [round(mu, 3), round(sd, 3)]
        dist = stats.norm(mu, sd)
    else:
        a, b = bp_lib.gamma_from_range(lo, hi, MASS)
        params = [round(a, 3), round(b, 3)]
        dist = stats.gamma(a=a, scale=1 / b)
    achieved = float(dist.cdf(hi) - dist.cdf(lo))
    # silent-failure guard: the elicited prior must actually encode the stated belief
    assert abs(achieved - MASS) < 0.005, (name, achieved)
    priors[name] = {**spec, "params": params, "mass_in_range": round(achieved, 4)}

# extra facts about the treatment-effect prior worth telling a beginner
mu_t, sd_t = priors["treatment_effect"]["params"]
tdist = stats.norm(mu_t, sd_t)
priors["treatment_effect"]["prior_P(effect<0)"] = round(float(tdist.cdf(0)), 3)
priors["treatment_effect"]["prior_P(effect<-5)"] = round(float(tdist.cdf(-5)), 3)

# ---- alternative priors for the "community of priors" sensitivity analysis --------------
# Skeptical (Spiegelhalter-style): centred on NO effect, with only a 5% chance that the
# drug lowers SBP by more than 10 mmHg.  Vague reference: centred on 0, very wide.
skeptical_sd = 10 / stats.norm.ppf(0.95)
priors["alternatives"] = {
    "skeptical": {
        "treatment_effect": [0.0, round(float(skeptical_sd), 3)],
        "why": "Centred on no effect; P(effect < -10 mmHg) = 5%. Stress-tests the conclusion "
        "against a doubter's prior.",
    },
    "vague_reference": {
        "treatment_effect": [0.0, 25.0],
        "why": "Centred on no effect, 95% of mass within +/-49 mmHg: lets the data speak "
        "almost alone.",
    },
}

with open(os.path.join(RESULTS, "priors.json"), "w") as f:
    json.dump(priors, f, indent=2)
print(json.dumps(priors, indent=2))

# ---- figure: each prior, with the elicited range shaded --------------------------------
fig, axes = plt.subplots(2, 2, figsize=(11, 7))
titles = {
    "treatment_effect": "Drug effect vs placebo (mmHg)",
    "intercept": "Follow-up SBP, placebo, average baseline (mmHg)",
    "baseline_slope": "Baseline slope (mmHg per mmHg)",
    "sigma": "Patient-level scatter, sigma (mmHg)",
}
for ax, name in zip(axes.ravel(), ["treatment_effect", "intercept", "baseline_slope", "sigma"]):
    p = priors[name]
    if p["family"] == "Normal":
        d = pz.Normal(*p["params"])
        label = f"Normal({p['params'][0]:.2f}, {p['params'][1]:.2f})"
    else:
        d = pz.Gamma(alpha=p["params"][0], beta=p["params"][1])
        label = f"Gamma({p['params'][0]:.2f}, {p['params'][1]:.3f})"
    d.plot_pdf(ax=ax, legend=False)
    lo, hi = p["range"]
    ax.axvspan(lo, hi, color="tab:green", alpha=0.12, label=f"stated range [{lo}, {hi}]")
    ax.set_title(f"{titles[name]}\n{label}; {100 * p['mass_in_range']:.0f}% of mass in range",
                 fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
axes[0, 0].axvline(0, color="k", lw=0.8, ls="--")
x = np.linspace(-35, 25, 400)
axes[0, 0].plot(x, stats.norm(0, skeptical_sd).pdf(x), color="tab:red", lw=1, ls=":",
                label="skeptical alternative")
axes[0, 0].legend(frameon=False, fontsize=8, loc="upper right")
fig.suptitle("Elicited priors (PreliZ maximum entropy, 95% of mass in the stated range)",
             fontweight="bold")
fig.tight_layout()
fig.savefig(os.path.join(RESULTS, "prior_elicitation.png"), dpi=150)
print("saved priors.json + prior_elicitation.png")
