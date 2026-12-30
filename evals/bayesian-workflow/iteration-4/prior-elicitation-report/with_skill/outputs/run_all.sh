#!/usr/bin/env bash
# Full pipeline, in workflow order. Usage:
#   PY=/path/to/env/python ./run_all.sh                         # synthetic data
#   BP_TRIAL_CSV=/path/to/trial.csv PY=/path/to/env/python ./run_all.sh   # real data
set -euo pipefail
cd "$(dirname "$0")"
PY="${PY:?set PY to the project environment python (never the system python)}"
SKILL="${BAYESIAN_SKILL_DIR:-$(git rev-parse --show-toplevel)/bayesian-workflow}"
R=bp-drug-ancova

"$PY" -m pytest -q test_bp_lib.py
"$PY" 01_simulate_data.py
"$PY" 02_elicit_priors.py
"$PY" 03_fit_model.py                > logs_03_fit_model.txt 2>&1
"$PY" 04_sensitivity_and_comparison.py > logs_04_sensitivity.txt 2>&1
"$PY" "$SKILL/scripts/diagnose_model.py" --idata $R/inference_data.nc --output $R/diagnostics.json
"$PY" "$SKILL/scripts/calibration_check.py" --idata $R/inference_data.nc --var-name sbp_post \
      --output $R/calibration.json --save-plots --plot-dir $R
"$PY" "$SKILL/scripts/check_diagnostics.py" --diagnostics $R/diagnostics.json \
      --calibration $R/calibration.json --psense $R/psense.json --output $R/check_report.json
"$PY" 05_build_report.py
