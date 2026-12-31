#!/usr/bin/env bash
# Reproduce the full analysis. Usage: PY=/path/to/env/python SKILL=/path/to/bayesian-workflow ./run_all.sh
set -euo pipefail
PY=${PY:-python}
SKILL=${SKILL:-$(git rev-parse --show-toplevel)/bayesian-workflow}
R=safety-program
cd "$(dirname "$0")"

$PY -m pytest -q test_helpers.py
$PY simulate_data.py
$PY fit_main.py
$PY "$SKILL/scripts/diagnose_model.py" --idata $R/inference_data.nc --output $R/diagnostics.json
$PY "$SKILL/scripts/calibration_check.py" --idata $R/inference_data.nc --var-name injuries \
    --output $R/calibration.json --save-plots --plot-dir $R
$PY "$SKILL/scripts/check_diagnostics.py" --diagnostics $R/diagnostics.json \
    --calibration $R/calibration.json --psense $R/psense.json --output $R/check_report.json
$PY sensitivity.py
$PY sensitivity_plots.py
$PY check_nb_alpha_prior.py
$PY check_trend_prior.py
