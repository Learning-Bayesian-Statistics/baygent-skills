"""
Calibration assessment for Bayesian models.

Tests whether the model's predictive distribution is calibrated with ArviZ's
``pot_c`` uniformity test on randomized PIT values (raw PIT and central
coverage), and saves ArviZ PIT-ECDF plots of exactly those values.

LOO-PIT is the default whenever a pointwise log-likelihood is available:
in-sample PPC-PIT uses the data twice and is conservative, so it flags correct
hierarchical models as under-confident. PPC-PIT remains the fallback and its
results are labelled in-sample.

Usage:
    python calibration_check.py --idata path/to/inference_data.nc
    python calibration_check.py --idata path/to/inference_data.nc --var-name obs --save-plots
    python calibration_check.py --idata path/to/inference_data.nc --pit ppc --save-plots
    python calibration_check.py --idata path/to/inference_data.nc --save-plots --plot-dir plots/
"""

import argparse
import functools
import json
import os
import sys
import warnings

import numpy as np
import xarray as xr

try:
    import arviz_plots as azp
    import arviz_stats as azs
    from arviz_base import convert_to_datatree

except ImportError:
    print(
        json.dumps(
            {
                "error": (
                    "arviz-stats, arviz-plots and arviz-base are required. "
                    "Install with: pip install 'arviz-stats>=1.3.3' 'arviz-plots>=1.3.2' arviz-base"
                )
            }
        )
    )
    sys.exit(1)

warnings.filterwarnings("ignore", category=FutureWarning)

DEFAULT_SEED = 214
COVERAGE_DIRECTION_THRESHOLD = 0.02

def compute_ppc_pit(
    predictive: xr.DataArray, observed: xr.DataArray, rng: np.random.Generator
) -> xr.DataArray:
    """Randomized PPC-PIT, ``(k_less + V * (k_eq + 1)) / (S + 1)`` with ``V ~ U(0, 1)``.

    ``S`` is the number of predictive draws (chain x draw). Ties (discrete data)
    are broken uniformly, and the result lies strictly inside (0, 1), so no
    observation lands exactly on 0, 0.5 or 1 (same construction as arviz-stats#477).
    """
    sample_dims = ("chain", "draw")
    n_draws = int(np.prod([predictive.sizes[d] for d in sample_dims]))
    k_less = (predictive < observed).sum(sample_dims)
    k_eq = (predictive == observed).sum(sample_dims)
    v = xr.DataArray(rng.uniform(size=observed.shape), dims=observed.dims)
    pit = (k_less + v * (k_eq + 1)) / (n_draws + 1)
    return pit.transpose(*observed.dims)


def _n_posterior_draws(dt) -> int:
    posterior = dt["posterior"]
    return int(posterior.sizes["chain"] * posterior.sizes["draw"])


def compute_loo_pit(dt, var_name: str, rng: np.random.Generator) -> xr.DataArray:
    """LOO-PIT from ArviZ, mapped strictly inside (0, 1) as ``(S * u + V) / (S + 1)``.

    ``azs.loo_pit`` returns exactly 0 or 1 when an observation lies outside every
    draw, which collapses the uniformity test's p-value. The map is the
    arviz-stats#477 construction for the tie-free case; ArviZ already randomizes
    discrete ties.
    """
    pit = azs.loo_pit(dt, var_names=[var_name])[var_name]
    n_draws = _n_posterior_draws(dt)
    v = xr.DataArray(rng.uniform(size=pit.shape), dims=pit.dims)
    return (n_draws * pit + v) / (n_draws + 1)


def unreliable_allowance(n_obs: int) -> int:
    """How many high-Pareto-k values a failed test can include and still count as misfit.

    An empirical calibration, not a bound: pot_c tests every order statistic, so a
    few adversarially placed PIT values can make it reject. In practice PSIS
    errors on high-k points pull LOO-PIT values mildly toward 0.5, and with at
    most 0.5*sqrt(n) of them, correct exact-posterior Gaussian and conjugate
    models kept misfit claims near the two-test size (~2.5%) while outlier
    misfits stayed visible (evals/calibration-null-power in the
    baygent-skills repository).
    """
    return int(0.5 * np.sqrt(n_obs))


def loo_reliability(dt, var_name: str) -> dict:
    """Pareto-k summary of the LOO-PIT values.

    ``reliable`` means a failed test may be reported as misfit (at most
    ``n_high_allowed`` values above ``good_k``); it does not mean every LOO-PIT
    value is accurate, and k below ``good_k`` does not guarantee that either.
    """
    loo = azs.loo(dt, var_name=var_name, pointwise=True)
    khat = np.asarray(loo.pareto_k, dtype=float).ravel()
    n_draws = _n_posterior_draws(dt)
    threshold = getattr(loo, "good_k", None)
    if threshold is None:
        threshold = min(1 - 1 / np.log10(n_draws), 0.7)
    n_high = int(np.sum(~(khat <= threshold)))  # non-finite k is unreliable too
    allowed = unreliable_allowance(khat.size)
    finite = khat[np.isfinite(khat)]
    return {
        "max_khat": round(float(finite.max()), 4) if finite.size else None,
        "n_high_khat": n_high,
        "khat_threshold": round(float(threshold), 4),
        "n_high_allowed": allowed,
        "reliable": n_high <= allowed,
    }


def _has_log_likelihood(dt, var_name: str) -> bool:
    return "log_likelihood" in dt.children and var_name in dt["log_likelihood"].data_vars


def _loo_draws_mismatch(dt, var_name: str) -> str | None:
    """Why LOO-PIT can't use this fit (beyond a missing log-likelihood), if anything."""
    if "posterior" not in dt.children:
        return "it has no posterior group"
    sizes = {
        group: (dt[group].sizes.get("chain"), dt[group].sizes.get("draw"))
        for group in ("posterior", "log_likelihood", "posterior_predictive")
    }
    if len(set(sizes.values())) > 1:
        return f"posterior, log_likelihood and posterior_predictive have different chain/draws {sizes}"
    return None


def resolve_pit_method(dt, var_name: str, requested: str) -> str:
    """``auto`` picks LOO-PIT whenever a usable pointwise log-likelihood exists.

    In-sample PPC-PIT uses the data twice and is conservative: for hierarchical
    models with few observations per group it flags correct models as
    under-confident, so it is only the fallback.
    """
    if requested not in {"auto", "loo", "ppc"}:
        raise ValueError(f"Unknown PIT method: {requested!r}.")
    has_loglik = _has_log_likelihood(dt, var_name)
    if requested == "loo" and not has_loglik:
        raise ValueError(
            f"LOO-PIT needs a log_likelihood group with '{var_name}'. Run "
            "pm.compute_log_likelihood(idata, model=model) first."
        )
    mismatch = _loo_draws_mismatch(dt, var_name) if has_loglik else None
    if requested == "loo" and mismatch:
        raise ValueError(
            f"LOO-PIT can't use this fit: {mismatch}. Keep the same draws in all "
            "three groups (don't thin one of them), or use --pit ppc."
        )
    if requested == "auto":
        return "loo" if has_loglik and not mismatch else "ppc"
    return requested


def _check_pit(values: np.ndarray) -> None:
    if (
        values.size == 0
        or not np.isfinite(values).all()
        or not ((values >= 0) & (values <= 1)).all()
    ):
        raise ValueError("PIT values must be finite, nonempty and lie in [0, 1].")


@functools.lru_cache(maxsize=1)
def _pot_c_problem() -> str | None:
    """Behaviour probe: None if ArviZ's pot_c behaves like arviz-stats >= 1.3.3.

    On a perfectly uniform grid no pointwise p-value falls below 0.5, and
    arviz-stats >= 1.3 returns exactly 0.5; arviz-stats 1.2 raises there and
    gives different p-values elsewhere, which would change verdicts silently.
    """
    probe = xr.Dataset({"pit": ("obs", (np.arange(50) + 0.5) / 50)})
    test = getattr(probe.azstats, "uniformity_test", None)
    if test is None:
        return "uniformity_test with pot_c is missing"
    try:
        result = test(dim="obs", method="pot_c")
    except (ValueError, TypeError, FloatingPointError) as error:
        return f"ArviZ said: {error}"
    p_value = float((result[0] if isinstance(result, tuple) else result)["pit"])
    if abs(p_value - 0.5) > 1e-9:
        return f"pot_c gave {p_value:.4g} on a perfectly uniform grid, not 0.5"
    return None


def evaluate_uniformity(pit: np.ndarray, ci_prob: float) -> dict:
    """ArviZ ``pot_c`` uniformity test on a 1-D array of PIT values.

    Returns the p-value, whether it clears ``alpha = 1 - ci_prob``, and the mean
    ECDF deviation from the diagonal (a descriptive direction statistic).
    """
    if not 0 < ci_prob < 1:
        raise ValueError("ci_prob must lie strictly between 0 and 1.")
    pit = np.asarray(pit, dtype=float)
    if pit.ndim != 1:
        raise ValueError("evaluate_uniformity expects a 1-D array of PIT values.")
    _check_pit(pit)
    problem = _pot_c_problem()
    if problem:
        raise RuntimeError(
            f"calibration requires arviz-stats>=1.3.3 ({problem}). Upgrade and rerun."
        )
    dataset = xr.Dataset({"pit": ("obs", pit)})
    try:
        result = dataset.azstats.uniformity_test(dim="obs", method="pot_c")
    except (ValueError, TypeError, FloatingPointError) as error:
        raise RuntimeError(
            "ArviZ's pot_c uniformity test failed; calibration requires "
            f"arviz-stats>=1.3.3. Upgrade and rerun. ArviZ said: {error}"
        ) from error
    p_values = result[0] if isinstance(result, tuple) else result
    p_value = float(p_values["pit"])
    if not np.isfinite(p_value) or not 0 <= p_value <= 1:
        raise ValueError("ArviZ returned an invalid uniformity p-value.")
    grid = np.linspace(0, 1, pit.size + 1)
    delta = np.searchsorted(np.sort(pit), grid, side="right") / pit.size - grid
    return {
        "p_value": p_value,
        "passed": bool(p_value >= 1 - ci_prob),
        "mean_delta": round(float(np.mean(delta)), 4),
    }


def prepare_pit_values(dt, var_name, pit_method, seed=DEFAULT_SEED) -> xr.DataArray:
    """Validate the predictive/observed pair and compute one PIT per observation.

    ``seed`` drives this script's own randomization (PPC-PIT ties, LOO-PIT
    boundaries). ArviZ's LOO-PIT randomizes discrete ties with its own fixed seed.
    """
    if pit_method not in {"loo", "ppc"}:
        raise ValueError(f"pit_method must be 'loo' or 'ppc', got {pit_method!r}.")
    predictive = dt["posterior_predictive"][var_name]
    observed = dt["observed_data"][var_name]
    if "chain" in observed.dims or "draw" in observed.dims:
        raise ValueError("Observed data cannot have chain/draw dimensions.")
    if set(predictive.dims) != set(observed.dims) | {"chain", "draw"}:
        raise ValueError(
            "Predictive dimensions must match observed dimensions plus chain/draw."
        )
    xr.align(predictive, observed, join="exact")
    for label, array in (("predictive", predictive), ("observed", observed)):
        if not array.size or not np.isfinite(array.values).all():
            raise ValueError(f"{label} data must be nonempty and finite.")
    rng = np.random.default_rng(seed)
    if pit_method == "loo":
        pit = compute_loo_pit(dt, var_name, rng)
    else:
        pit = compute_ppc_pit(predictive, observed, rng)
    _check_pit(np.asarray(pit.values))
    return pit


def _diagnose(
    well_calibrated: bool,
    mean_cov_delta: float,
    mean_pit_delta: float,
    in_sample: bool,
    reliability: dict | None,
) -> str:
    n_high = reliability["n_high_khat"] if reliability else 0
    detail = (
        f"{n_high} observations with Pareto-k above {reliability['khat_threshold']}"
        if n_high
        else ""
    )
    if well_calibrated:
        if n_high:
            return f"well-calibrated ({detail}; their LOO-PIT values are approximate)"
        return "well-calibrated"
    if reliability is not None and not reliability["reliable"]:
        return (
            f"inconclusive: LOO-PIT unreliable ({detail}, more than the "
            f"{reliability['n_high_allowed']} a failure can absorb); use refit-based "
            "LOO (azs.reloo, azs.loo_kfold) before judging calibration"
        )
    diagnosis = _misfit_direction(mean_cov_delta, mean_pit_delta, in_sample)
    if n_high:
        diagnosis += f" ({detail}; too few to explain the failure)"
    return diagnosis


def _misfit_direction(mean_cov_delta: float, mean_pit_delta: float, in_sample: bool) -> str:
    threshold = COVERAGE_DIRECTION_THRESHOLD
    if abs(mean_pit_delta) > threshold and abs(mean_pit_delta) > abs(mean_cov_delta):
        side = "high" if mean_pit_delta > 0 else "low"
        return f"location bias: predictions systematically too {side}"
    if mean_cov_delta > threshold:
        if in_sample:
            return (
                "under-confident in-sample PPC-PIT; may reflect double use of the "
                "data (conservative) — use LOO-PIT"
            )
        return "under-confident (predictions too uncertain)"
    if mean_cov_delta < -threshold:
        return "over-confident (predictions too certain)"
    return "non-uniform predictive PIT; no dominant mean coverage direction"


def assess_calibration(
    dt, var_name, pit_method, ci_prob=0.99, *, seed=DEFAULT_SEED, pit_values=None
):
    """Raw-PIT and central-coverage ``pot_c`` tests; calibrated only if both pass.

    ``pit_method`` is the resolved method ("loo" or "ppc"). Pass the same
    ``pit_values`` to plotting so figures show exactly the tested values.
    """
    if pit_method not in {"loo", "ppc"}:
        raise ValueError(f"pit_method must be 'loo' or 'ppc', got {pit_method!r}.")
    if pit_values is None:
        pit_values = prepare_pit_values(dt, var_name, pit_method, seed)
    values = np.asarray(pit_values, dtype=float).reshape(-1)
    _check_pit(values)
    pit = evaluate_uniformity(values, ci_prob)
    coverage = evaluate_uniformity(2 * np.abs(values - 0.5), ci_prob)
    well_calibrated = pit["passed"] and coverage["passed"]
    in_sample = pit_method == "ppc"
    reliability = None if in_sample else loo_reliability(dt, var_name)
    return {
        "uniformity_method": "pot_c",
        "significance_level": round(1 - ci_prob, 12),
        "pit_p_value": pit["p_value"],
        "coverage_p_value": coverage["p_value"],
        "pit_uniformity_passed": pit["passed"],
        "coverage_uniformity_passed": coverage["passed"],
        # pot_c computes no confidence bands; kept as null for JSON consumers.
        "pit_ecdf_inside_bands": None,
        "coverage_ecdf_inside_bands": None,
        "well_calibrated": well_calibrated,
        "mean_coverage_deviation": coverage["mean_delta"],
        "mean_pit_deviation": pit["mean_delta"],
        "calibration_diagnosis": _diagnose(
            well_calibrated, coverage["mean_delta"], pit["mean_delta"], in_sample, reliability
        ),
        "pit_in_sample": in_sample,
        "loo_reliability": reliability,
    }


def ecdf_grid_is_unscaled() -> bool:
    """Behaviour probe: does ArviZ's PIT ECDF evaluate on the full [0, 1] grid?

    arviz-stats < 1.3.3 built the grid from min to max of the values and divided
    by the max (arviz-stats#451), which silently distorts PIT-ECDF figures.
    ``plot_ecdf_pit`` draws exactly this public ECDF, so checking it on values
    whose max is below 1 tells whether the figures can be trusted.
    """
    probe = xr.DataArray([0.1, 0.2, 0.3, 0.4], dims="draw")
    ecdf = probe.azstats.ecdf(dim="draw", pit=True, npoints=4)
    grid = np.asarray(ecdf.sel(plot_axis="x"), dtype=float).ravel()
    values = np.asarray(ecdf.sel(plot_axis="y"), dtype=float).ravel()
    expected_grid = np.linspace(0, 1, 4)
    # With pit=True the y values are the ECDF difference, ECDF(x) - x.
    expected_values = (
        np.searchsorted([0.1, 0.2, 0.3, 0.4], expected_grid, side="right") / 4 - expected_grid
    )
    return bool(
        grid.shape == expected_grid.shape
        and np.allclose(grid, expected_grid)
        and np.allclose(values, expected_values)
    )


def save_pit_plot(pit_values, var_name, output_path, *, coverage, ci_prob, title):
    """Save ArviZ's PIT-ECDF plot of exactly the tested PIT values.

    Returns the path, or None when the installed ArviZ would draw a distorted
    figure (see ``ecdf_grid_is_unscaled``); the verdict does not depend on it.
    """
    if not ecdf_grid_is_unscaled():
        return None
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    values = np.asarray(pit_values, dtype=float).reshape(1, -1)
    dt = xr.DataTree.from_dict(
        {"pit": xr.Dataset({var_name: (("chain", "draw"), values)})}
    )
    pc = azp.plot_ecdf_pit(
        dt,
        group="pit",
        coverage=coverage,
        method="pot_c",
        envelope_prob=ci_prob,
        backend="matplotlib",
        visuals={"title": False},  # our title replaces ArviZ's variable-name title
    )
    if hasattr(pc, "add_title"):
        pc.add_title(title)
    try:
        pc.savefig(output_path)
    finally:
        plt.close("all")
    return output_path


PLOT_SKIPPED_NOTE = (
    "Figures skipped: the installed arviz-stats evaluates the PIT-ECDF on a grid "
    "rescaled by max(PIT) (fixed in arviz-stats>=1.3.3), so they would be "
    "distorted. The verdict above does not depend on them."
)


def _fail(message: str) -> None:
    print(json.dumps({"error": message}))
    sys.exit(1)


def _detect_var_name(dt) -> str:
    pp_vars = set(dt["posterior_predictive"].data_vars)
    obs_vars = set(dt["observed_data"].data_vars)
    common = sorted(pp_vars & obs_vars)
    if not common:
        _fail(
            f"No common variables between posterior_predictive {sorted(pp_vars)} "
            f"and observed_data {sorted(obs_vars)}."
        )
    if len(common) > 1:
        print(
            f"Warning: multiple common variables found: {common}. Using '{common[0]}'.",
            file=sys.stderr,
        )
    return common[0]


def main():
    parser = argparse.ArgumentParser(description="Bayesian model calibration check")
    parser.add_argument("--idata", required=True, help="Path to InferenceData (.nc file)")
    parser.add_argument(
        "--var-name",
        default=None,
        help="Name of the observed variable (auto-detected if not specified)",
    )
    parser.add_argument("--output", default=None, help="Path to save JSON report")
    parser.add_argument("--save-plots", action="store_true", help="Save calibration plots")
    parser.add_argument(
        "--pit",
        choices=("auto", "loo", "ppc"),
        default="auto",
        help="auto (default) uses LOO-PIT when a log_likelihood exists, else in-sample PPC-PIT",
    )
    parser.add_argument("--loo-pit", action="store_true", help="Alias for --pit loo")
    parser.add_argument("--plot-dir", default=".", help="Directory for saved plots (default: .)")
    parser.add_argument(
        "--ci-prob",
        type=float,
        default=0.99,
        help="One minus the uniformity significance level (default: 0.99)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Seed for the PIT randomization (default: {DEFAULT_SEED})",
    )
    args = parser.parse_args()
    if args.loo_pit and args.pit == "ppc":
        _fail("--loo-pit and --pit ppc contradict each other.")
    requested = "loo" if args.loo_pit else args.pit

    try:
        dt = convert_to_datatree(args.idata)
    except Exception as e:  # noqa: BLE001 -- CLI boundary reports loader failures
        _fail(f"Could not load InferenceData: {e}")
    if "posterior_predictive" not in dt.children:
        _fail("No posterior_predictive group. Run pm.sample_posterior_predictive() first.")
    if "observed_data" not in dt.children:
        _fail("No observed_data group. Cannot compute calibration.")

    var_name = args.var_name or _detect_var_name(dt)
    if var_name not in dt["posterior_predictive"].data_vars:
        available = list(dt["posterior_predictive"].data_vars)
        _fail(f"Variable '{var_name}' not found in posterior_predictive. Available: {available}")
    if var_name not in dt["observed_data"].data_vars:
        _fail(f"No observed data for '{var_name}'. Cannot compute calibration.")

    try:
        pit_method = resolve_pit_method(dt, var_name, requested)
        pit_values = prepare_pit_values(dt, var_name, pit_method, args.seed)
        assessment = assess_calibration(
            dt, var_name, pit_method, args.ci_prob, seed=args.seed, pit_values=pit_values
        )
    except (RuntimeError, ValueError) as e:
        _fail(str(e))

    report = {
        "variable": var_name,
        "n_observations": int(dt["observed_data"][var_name].size),
        "pit_method": f"{pit_method}_pit",
        "uniformity_method": assessment["uniformity_method"],
        "assessment": assessment,
    }

    if args.save_plots:
        os.makedirs(args.plot_dir, exist_ok=True)
        label = "LOO-PIT" if pit_method == "loo" else "PPC-PIT (in-sample)"
        plots = {
            key: save_pit_plot(
                pit_values,
                var_name,
                os.path.join(args.plot_dir, f"pit_{suffix}.png"),
                coverage=coverage,
                ci_prob=args.ci_prob,
                title=f"{var_name}: {label}{' coverage' if coverage else ''}",
            )
            for key, suffix, coverage in (
                ("pit_ecdf", "ecdf", False),
                ("coverage", "coverage", True),
            )
        }
        report["plots"] = plots
        if any(path is None for path in plots.values()):
            report["plot_notes"] = [PLOT_SKIPPED_NOTE]

    output = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        with open(args.output, "w") as f:
            f.write(output)
        print(f"Report saved to {args.output}")
    else:
        print(output)


if __name__ == "__main__":
    main()
