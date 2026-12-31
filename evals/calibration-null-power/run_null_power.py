"""False-alarm and power evidence for calibration_check.py's verdict.

Every setting draws data, runs the real ``prepare_pit_values`` +
``assess_calibration`` path and records whether the model was flagged
(``well_calibrated`` False). Nulls use correct models, so flags are false
alarms; power settings use misspecified models, so flags are detections.

- Exact PPC nulls: y and y_rep from the same predictive distribution.
- LOO nulls: conjugate models with exact posterior draws (no MCMC noise).
- Fitted PPC settings ("ppc_fitted_*") document the known limitation of
  in-sample PPC-PIT (data used twice); they are reported, never gated.

Usage:
    python evals/calibration-null-power/run_null_power.py --out results.json
    python evals/calibration-null-power/run_null_power.py --only loo_null_conjugate --reps 50
"""

import argparse
import importlib.util
import json
import os
import platform
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "bayesian-workflow/scripts/calibration_check.py"
N_OBS, CHAINS, DRAWS = 500, 4, 1000
CI_PROB = 0.99
NULL_BAR, POWER_BAR = 0.05, 0.80

_cal = None


def _calibration():
    global _cal
    if _cal is None:
        spec = importlib.util.spec_from_file_location("calibration_check", SCRIPT)
        _cal = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_cal)
    return _cal


def _tree(y_rep, y, loglik=None, posterior=None):
    from arviz_base import from_dict

    groups = {"posterior_predictive": {"y": y_rep}, "observed_data": {"y": y}}
    if loglik is not None:
        groups["log_likelihood"] = {"y": loglik}
        groups["posterior"] = posterior
    return from_dict(groups, dims={"y": ["obs"]})


def _ppc_exact(rng, family, sd_ratio=1.0, shift=0.0):
    shape = (CHAINS, DRAWS, N_OBS)
    if family == "normal":
        mu = rng.normal(size=N_OBS)
        y = mu + rng.normal(size=N_OBS)
        y_rep = mu + shift + sd_ratio * rng.normal(size=shape)
    elif family == "poisson":
        y, y_rep = rng.poisson(3.0, N_OBS), rng.poisson(3.0, shape)
    elif family == "bernoulli":
        y, y_rep = rng.random(N_OBS) < 0.3, rng.random(shape) < 0.3
    else:
        raise ValueError(family)
    return _tree(y_rep, y), "ppc"


def _hierarchical(rng, J, n, tau, sigma_data=1.0, method="loo", draws=DRAWS, contam=0.0):
    """y_ij ~ N(theta_j, 1) model, theta_j ~ N(0, tau); exact posterior draws.

    ``contam`` gives that share of the data noise SD 5 (outliers the model does not expect).

    J=1 with a vague tau is the non-hierarchical conjugate normal model.
    """
    S = CHAINS * draws
    g = np.repeat(np.arange(J), n)
    noise_sd = sigma_data
    if contam:  # drawn only here, so the other settings keep their random streams
        noise_sd = np.where(rng.random(J * n) < contam, 5.0, sigma_data)
    y = rng.normal(0, tau, J)[g] + noise_sd * rng.normal(size=J * n)
    v = 1 / (1 / tau**2 + n)
    theta = v * np.bincount(g, y, J) + np.sqrt(v) * rng.normal(size=(S, J))
    y_rep = theta[:, g] + rng.normal(size=(S, J * n))
    loglik = -0.5 * (y - theta[:, g]) ** 2 - 0.5 * np.log(2 * np.pi)
    reshape = lambda a: a.reshape(CHAINS, draws, *a.shape[1:])  # noqa: E731
    dt = _tree(reshape(y_rep), y, reshape(loglik), {"theta": reshape(theta)})
    return dt, method


def _unbalanced(rng, n_big, big_n, n_single, tau, draws=DRAWS):
    """Correct y_ij ~ N(theta_j, 1) model with big groups plus singleton groups.

    The singletons carry the high Pareto-k values, a handful per dataset, so the
    allowance is actually used (added in review, 2026-10-25).
    """
    S = CHAINS * draws
    sizes = np.r_[np.full(n_big, big_n), np.ones(n_single, int)]
    J = sizes.size
    g = np.repeat(np.arange(J), sizes)
    y = rng.normal(0, tau, J)[g] + rng.normal(size=g.size)
    v = 1 / (1 / tau**2 + sizes)
    theta = v * np.bincount(g, y, J) + np.sqrt(v) * rng.normal(size=(S, J))
    y_rep = theta[:, g] + rng.normal(size=(S, g.size))
    loglik = -0.5 * (y - theta[:, g]) ** 2 - 0.5 * np.log(2 * np.pi)
    reshape = lambda a: a.reshape(CHAINS, draws, *a.shape[1:])  # noqa: E731
    return _tree(reshape(y_rep), y, reshape(loglik), {"theta": reshape(theta)}), "loo"


def _setting(kind, gated, build):
    return {"kind": kind, "gated": gated, "build": build}


SETTINGS = {
    "ppc_null_continuous": _setting("null", True, lambda r: _ppc_exact(r, "normal")),
    "ppc_null_poisson": _setting("null", True, lambda r: _ppc_exact(r, "poisson")),
    "ppc_null_bernoulli": _setting("null", True, lambda r: _ppc_exact(r, "bernoulli")),
    "loo_null_conjugate": _setting("null", True, lambda r: _hierarchical(r, 1, N_OBS, 10.0)),
    "ppc_power_sd1.5": _setting("power", True, lambda r: _ppc_exact(r, "normal", sd_ratio=1.5)),
    "ppc_power_sd0.67": _setting("power", True, lambda r: _ppc_exact(r, "normal", sd_ratio=0.67)),
    "ppc_power_shift0.5": _setting("power", True, lambda r: _ppc_exact(r, "normal", shift=0.5)),
    "ppc_power_sd1.2": _setting("power", False, lambda r: _ppc_exact(r, "normal", sd_ratio=1.2)),
    "loo_power_sigma1.5": _setting("power", True, lambda r: _hierarchical(r, 50, 10, 1.0, sigma_data=1.5)),
    "loo_power_sigma0.67": _setting("power", True, lambda r: _hierarchical(r, 50, 10, 1.0, sigma_data=0.67)),
}
for J, n, tau in [(500, 1, 1.0), (250, 2, 1.0), (100, 5, 1.0), (50, 10, 1.0), (10, 50, 1.0), (50, 10, 0.3)]:
    SETTINGS[f"loo_null_hier_J{J}_n{n}_tau{tau}"] = _setting(
        "null", True, lambda r, J=J, n=n, tau=tau: _hierarchical(r, J, n, tau)
    )
    SETTINGS[f"ppc_fitted_hier_J{J}_n{n}_tau{tau}"] = _setting(
        "limitation", False, lambda r, J=J, n=n, tau=tau: _hierarchical(r, J, n, tau, method="ppc")
    )
# Large n with one observation per group: many high Pareto-k values, so LOO-PIT is
# unreliable. The verdict must call failures inconclusive here, not claim misfit.
SETTINGS["loo_null_hier_J2000_n1_tau1.0"] = _setting("null", True, lambda r: _hierarchical(r, 2000, 1, 1.0))
SETTINGS["loo_null_hier_J5000_n1_tau1.0_S1000"] = _setting(
    "null", True, lambda r: _hierarchical(r, 5000, 1, 1.0, draws=250)
)
# Failures may absorb up to 0.5*sqrt(n) high-k values (calibration_check.unreliable_allowance).
# n = 2000 with 2 obs/group: high-k counts (34-62) always exceed the allowance (22), so this
# checks the allowance is not too generous where unreliable values are common.
SETTINGS["loo_null_hier_J1000_n2_tau1.0"] = _setting("null", True, lambda r: _hierarchical(r, 1000, 2, 1.0))
# Outliers raise a few Pareto-k values *and* make the model miscalibrated.
# Correct models where the allowance is in use: big groups plus singletons.
SETTINGS["loo_null_unbal_n500_s10_tau30"] = _setting("null", True, lambda r: _unbalanced(r, 49, 10, 10, 30.0))
SETTINGS["loo_null_unbal_n2000_s24_tau100"] = _setting(
    "null", True, lambda r: _unbalanced(r, 98, 20, 24, 100.0)
)
SETTINGS["loo_power_hier_J50_n10_contam5"] = _setting(
    "power", True, lambda r: _hierarchical(r, 50, 10, 1.0, contam=0.05)
)
SETTINGS["loo_power_hier_J100_n5_contam5"] = _setting(
    "power", False, lambda r: _hierarchical(r, 100, 5, 1.0, contam=0.05)
)
# One observation per group: about 1 in 5 values has high k, so even a clear misfit
# is reported inconclusive (refit-based LOO needed). Reported, not gated.
SETTINGS["loo_limit_hier_J500_n1_sd1.5"] = _setting(
    "limitation", False, lambda r: _hierarchical(r, 500, 1, 1.0, sigma_data=1.5)
)


def simulate(setting: str, rep: int) -> dict:
    """Run one dataset through the real verdict path.

    ``test_failed``: the raw-PIT or coverage pot_c test rejected uniformity.
    ``misfit_claimed``: the verdict presents that failure as model misfit (an
    inconclusive diagnosis, e.g. unreliable LOO or in-sample PPC, is no claim).
    ``allowance_used``: 1 to 0.5*sqrt(n) high-Pareto-k values, so a failure would
    still count as misfit (shows whether a setting exercises the allowance).
    """
    index = list(SETTINGS).index(setting)
    rng = np.random.default_rng(np.random.SeedSequence([index, rep]))
    dt, method = SETTINGS[setting]["build"](rng)
    cal = _calibration()
    pit = cal.prepare_pit_values(dt, "y", method, seed=rep)
    out = cal.assess_calibration(dt, "y", method, CI_PROB, seed=rep, pit_values=pit)
    diagnosis = out["calibration_diagnosis"]
    inconclusive = diagnosis.startswith(("inconclusive", "under-confident in-sample"))
    failed = not out["well_calibrated"]
    rel = out["loo_reliability"]
    allowance_used = bool(rel and 0 < rel["n_high_khat"] <= rel["n_high_allowed"])
    return {"test_failed": failed, "misfit_claimed": failed and not inconclusive, "allowance_used": allowance_used}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def _run(args):
    return simulate(*args)


def gated_metric(setting: str) -> str:
    """PPC settings test the pot_c machinery; LOO settings test the verdict users see."""
    if setting.startswith("loo_"):
        return "misfit_claimed"
    return "test_failed"


def evaluate(setting: str, reps: int, workers: int) -> dict:
    with ProcessPoolExecutor(max_workers=workers) as pool:
        runs = list(pool.map(_run, [(setting, rep) for rep in range(reps)], chunksize=4))
    spec = SETTINGS[setting]
    metric = gated_metric(setting)
    counts = {
        name: int(sum(run[name] for run in runs))
        for name in ("test_failed", "misfit_claimed", "allowance_used")
    }
    k = counts[metric]
    low, high = wilson(k, reps)
    if not spec["gated"]:
        verdict = None
    elif spec["kind"] == "null":
        verdict = bool(high < NULL_BAR)
    else:
        verdict = bool(k / reps >= POWER_BAR)
    return {
        "kind": spec["kind"],
        "gated": spec["gated"],
        "gated_metric": metric,
        "n": reps,
        "test_failed": counts["test_failed"],
        "misfit_claimed": counts["misfit_claimed"],
        "allowance_used": counts["allowance_used"],
        "rate": round(k / reps, 4),
        "wilson95": [round(low, 4), round(high, 4)],
        "passes_bar": verdict,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--reps", type=int, default=None, help="override the default replicate counts")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()

    import arviz_stats
    import pymc  # noqa: F401  -- recorded only, to identify the env

    results = {
        "meta": {
            "n_obs": N_OBS,
            "draws": f"{CHAINS}x{DRAWS}",
            "alpha": round(1 - CI_PROB, 12),
            "null_bar": f"Wilson 95% upper < {NULL_BAR}",
            "power_bar": f"rate >= {POWER_BAR}",
            "python": platform.python_version(),
            "pymc": sys.modules["pymc"].__version__,
            "arviz_stats": arviz_stats.__version__,
        },
        "settings": {},
    }
    for setting in args.only or SETTINGS:
        if args.reps:
            reps = args.reps
        elif "_J2000_" in setting or "_J5000_" in setting:
            reps = 300  # large n: each replicate costs seconds
        elif SETTINGS[setting]["kind"] == "null" or setting.startswith("ppc_power"):
            reps = 1000
        else:
            reps = 500
        results["settings"][setting] = evaluate(setting, reps, args.workers)
        print(setting, json.dumps(results["settings"][setting]), flush=True)
    gated = [s for s in results["settings"].values() if s["gated"]]
    results["all_gated_pass"] = all(s["passes_bar"] for s in gated)
    Path(args.out).write_text(json.dumps(results, indent=2))
    print("all_gated_pass:", results["all_gated_pass"])


if __name__ == "__main__":
    main()
