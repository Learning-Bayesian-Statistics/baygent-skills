"""Mutation gate for the calibration verdict.

Each mutant is a pre-registered *semantic* defect (its ``intent`` was fixed
before the tests were written). ``patches`` are exact-text edits that realise
the intent against the current code; every edit must apply exactly once, so a
refactor that silently orphans a mutant fails loudly instead of "passing".

Run (from the repo root, in each supported environment):

    python evals/smoke/calibration_mutants.py

Exit status is 1 if any mutant survives the fast calibration tests.
"""

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CAL = "bayesian-workflow/scripts/calibration_check.py"
CHK = "bayesian-workflow/scripts/check_diagnostics.py"
TESTS = "evals/smoke/test_calibration_check.py"
COPY = ["bayesian-workflow/scripts", "evals/smoke", "evals/calibration-null-power"]

MUTANTS = [
    {"id": "M1", "intent": "diagnosis direction flipped (under <-> over)", "patches": [
        (CAL, "    threshold = COVERAGE_DIRECTION_THRESHOLD\n",
         "    threshold = COVERAGE_DIRECTION_THRESHOLD\n    mean_cov_delta = -mean_cov_delta\n")]},
    {"id": "M2", "intent": "pot_c verdict always passes", "patches": [
        (CAL, '"passed": bool(p_value >= 1 - ci_prob),', '"passed": True,')]},
    {"id": "M3", "intent": "PIT and coverage p-values swapped in the output", "patches": [
        (CAL, '"pit_p_value": pit["p_value"],\n        "coverage_p_value": coverage["p_value"],',
         '"pit_p_value": coverage["p_value"],\n        "coverage_p_value": pit["p_value"],')]},
    {"id": "M4", "intent": "coverage transform applied twice in the verdict path", "patches": [
        (CAL, "coverage = evaluate_uniformity(2 * np.abs(values - 0.5), ci_prob)",
         "coverage = evaluate_uniformity(2 * np.abs(2 * np.abs(values - 0.5) - 0.5), ci_prob)")]},
    {"id": "M5", "intent": "coverage pre-transformed before plot_ecdf_pit(coverage=True)", "patches": [
        (CAL, "    values = np.asarray(pit_values, dtype=float).reshape(1, -1)\n",
         "    values = np.asarray(pit_values, dtype=float).reshape(1, -1)\n    if coverage:\n        values = 2 * np.abs(values - 0.5)\n")]},
    {"id": "M6", "intent": "LOO-PIT boundary randomization removed", "patches": [
        (CAL, "    return (n_draws * pit + v) / (n_draws + 1)", "    return pit")]},
    {"id": "M7", "intent": "alpha compared the wrong way (p < alpha passes)", "patches": [
        (CAL, "bool(p_value >= 1 - ci_prob)", "bool(p_value < 1 - ci_prob)")]},
    {"id": "M8", "intent": "well_calibrated = pit_passed or coverage_passed", "patches": [
        (CAL, 'well_calibrated = pit["passed"] and coverage["passed"]', 'well_calibrated = pit["passed"] or coverage["passed"]')]},
    {"id": "M9", "intent": "k_eq instead of k_eq + 1 in the randomized PIT", "patches": [
        (CAL, "pit = (k_less + v * (k_eq + 1)) / (n_draws + 1)", "pit = (k_less + v * k_eq) / (n_draws + 1)")]},
    {"id": "M10", "intent": "S instead of S + 1 in the randomized PIT", "patches": [
        (CAL, "pit = (k_less + v * (k_eq + 1)) / (n_draws + 1)", "pit = (k_less + v * (k_eq + 1)) / n_draws")]},
    {"id": "M11", "intent": "V drawn from an unseeded generator", "patches": [
        (CAL, "    v = xr.DataArray(rng.uniform(size=observed.shape), dims=observed.dims)",
         "    v = xr.DataArray(np.random.default_rng().uniform(size=observed.shape), dims=observed.dims)")]},
    {"id": "M12", "intent": "observation dims not flattened before the test", "patches": [
        (CAL, "values = np.asarray(pit_values, dtype=float).reshape(-1)", "values = np.asarray(pit_values, dtype=float)")]},
    {"id": "M13", "intent": "diagnosis threshold 0.02 -> 0.2", "patches": [
        (CAL, "COVERAGE_DIRECTION_THRESHOLD = 0.02", "COVERAGE_DIRECTION_THRESHOLD = 0.2")]},
    {"id": "M14", "intent": "auto resolves to PPC even when a log_likelihood exists", "patches": [
        (CAL, 'return "loo" if has_loglik and not mismatch else "ppc"', 'return "ppc"')]},
    {"id": "M15", "intent": "PPC under-confident failure not marked in-sample (caveat and inconclusive rating lost)", "patches": [
        (CAL, "        if in_sample:\n", "        if False:\n")]},
    # Added after a first review (the tests were extended to kill them).
    {"id": "X1", "intent": "auto picks LOO when a log_likelihood exists for another variable", "patches": [
        (CAL, 'return "log_likelihood" in dt.children and var_name in dt["log_likelihood"].data_vars',
         'return "log_likelihood" in dt.children')]},
    {"id": "X2", "intent": "CLI ignores --ci-prob", "patches": [
        (CAL, "dt, var_name, pit_method, args.ci_prob, seed=args.seed, pit_values=pit_values",
         "dt, var_name, pit_method, seed=args.seed, pit_values=pit_values")]},
    {"id": "X3", "intent": "CLI ignores --seed", "patches": [
        (CAL, "pit_values = prepare_pit_values(dt, var_name, pit_method, args.seed)",
         "pit_values = prepare_pit_values(dt, var_name, pit_method)")]},
    {"id": "X4", "intent": "LOO boundary jitter is the deterministic midpoint", "patches": [
        (CAL, "    return (n_draws * pit + v) / (n_draws + 1)", "    return (n_draws * pit + 0.5) / (n_draws + 1)")]},
    {"id": "X5", "intent": "any under-confident diagnosis rated inconclusive, ignoring pit_in_sample", "patches": [
        (CHK, 'if assessment.get("pit_in_sample") and diagnosis.startswith("under-confident in-sample"):',
         'if diagnosis.startswith("under-confident"):')]},
    {"id": "X6", "intent": "Pareto-k threshold fixed at 0.7 regardless of the draw count", "patches": [
        (CAL, '    threshold = getattr(loo, "good_k", None)\n', "    threshold = 0.7\n")]},
    {"id": "X7", "intent": "high Pareto-k failures reported as misfit, not inconclusive", "patches": [
        (CAL, '    if reliability is not None and not reliability["reliable"]:\n',
         "    if False:\n")]},
    {"id": "X8", "intent": "location bias never diagnosed", "patches": [
        (CAL, "    if abs(mean_pit_delta) > threshold and abs(mean_pit_delta) > abs(mean_cov_delta):",
         "    if False:")]},
    {"id": "X9", "intent": "auto ignores mismatched draws between groups", "patches": [
        (CAL, "        return \"loo\" if has_loglik and not mismatch else \"ppc\"", "        return \"loo\" if has_loglik else \"ppc\"")]},
    # Added with the sqrt(n) allowance (side-agent note + spike, 2026-10-24).
    {"id": "X10", "intent": "any high Pareto-k makes a failure inconclusive (no allowance)", "patches": [
        (CAL, '        "reliable": n_high <= allowed,', '        "reliable": n_high == 0,')]},
    {"id": "X11", "intent": "non-finite Pareto-k not counted as unreliable", "patches": [
        (CAL, "    n_high = int(np.sum(~(khat <= threshold)))", "    n_high = int(np.sum(khat > threshold))")]},
    # Added after a final review (regressions that survived the gate).
    {"id": "X12", "intent": "allowance computed from the draw count, not the observation count", "patches": [
        (CAL, "    allowed = unreliable_allowance(khat.size)", "    allowed = unreliable_allowance(n_draws)")]},
    {"id": "X13", "intent": "allowance boundary made exclusive", "patches": [
        (CAL, '        "reliable": n_high <= allowed,', '        "reliable": n_high < allowed,')]},
    {"id": "X14", "intent": "max_khat can be NaN or inf (breaks strict JSON)", "patches": [
        (CAL, '        "max_khat": round(float(finite.max()), 4) if finite.size else None,',
         '        "max_khat": round(float(np.nanmax(khat)), 4),')]},
    {"id": "X15", "intent": "a pass within the allowance loses its Pareto-k caveat", "patches": [
        (CAL, "    if well_calibrated:\n        if n_high:\n",
         "    if well_calibrated:\n        if reliability is not None and not reliability[\"reliable\"]:\n")]},
]


def _apply(root: Path, patches: list[tuple[str, str, str]]) -> None:
    for rel, old, new in patches:
        path = root / rel
        text = path.read_text()
        count = text.count(old)
        if count != 1:
            raise RuntimeError(f"patch target occurs {count}x in {rel}: {old!r}")
        path.write_text(text.replace(old, new))


def run_mutant(mutant: dict) -> bool:
    """Return True if the fast calibration tests kill the mutant."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for rel in COPY:
            shutil.copytree(REPO / rel, root / rel, ignore=shutil.ignore_patterns("__pycache__"))
        _apply(root, mutant["patches"] or [])
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", TESTS, "-q", "-x", "-m", "not slow", "-p", "no:cacheprovider"],
            cwd=root,
            capture_output=True,
            text=True,
        )
        # Only failing tests (exit 1) kill a mutant. Any other exit (interrupted,
        # internal error, collection error) is reported, not counted as a kill.
        if proc.returncode not in (0, 1):
            raise RuntimeError(
                f"{mutant['id']}: pytest exited {proc.returncode}, not a test failure:\n"
                + (proc.stdout + proc.stderr)[-3000:]
            )
        return proc.returncode == 1


def main() -> None:
    only = set(sys.argv[1:])  # optional mutant ids, e.g. X12 X13
    selected = [m for m in MUTANTS if not only or m["id"] in only]
    missing = [m["id"] for m in MUTANTS if not m["patches"]]
    if missing:
        sys.exit(f"mutants without patches: {missing}")
    # A copy that fails unmutated would make every mutant look "killed".
    if run_mutant({"id": "baseline", "patches": []}):
        sys.exit("baseline: the unmutated copy fails the fast tests; fix that first")
    print(json.dumps({"id": "baseline", "passes": True}), flush=True)
    survivors = []
    for mutant in selected:
        killed = run_mutant(mutant)
        print(json.dumps({"id": mutant["id"], "intent": mutant["intent"], "killed": killed}), flush=True)
        if not killed:
            survivors.append(mutant["id"])
    print(json.dumps({"total": len(selected), "survivors": survivors}))
    sys.exit(1 if survivors else 0)


if __name__ == "__main__":
    main()
