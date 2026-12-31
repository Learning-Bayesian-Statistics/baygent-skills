#!/usr/bin/env bash
# Reproduce the whole analysis end to end. Usage: PY=/path/to/env/python ./run_all.sh
set -euo pipefail
PY=${PY:-python}
SKILL_SCRIPTS=${SKILL_SCRIPTS:-$(git rev-parse --show-toplevel)/bayesian-workflow/scripts}
R=school-scores-hierarchical
cd "$(dirname "$0")"

"$PY" -m pytest -q test_school_utils.py                      # unit tests for the pure logic
"$PY" make_data.py                                           # synthetic data (seed 2592)
"$PY" prior_check.py                                         # prior predictive check
"$PY" fit.py                                                 # nutpie fits (main + 3 comparison models)
"$PY" "$SKILL_SCRIPTS/diagnose_model.py" --idata $R/inference_data.nc --output $R/diagnostics.json
"$PY" "$SKILL_SCRIPTS/calibration_check.py" --idata $R/inference_data.nc --var-name score \
      --output $R/calibration.json --save-plots --plot-dir $R
"$PY" postprocess.py > postprocess.log 2>&1                   # estimates, PPCs, LOO, psense, cross-checks
"$PY" sbc.py > sbc.log 2>&1                                   # simulation-based calibration
"$PY" recovery_check.py > recovery.log 2>&1                    # fixed-truth recovery over 50 new datasets
"$PY" "$SKILL_SCRIPTS/check_diagnostics.py" --diagnostics $R/diagnostics.json \
      --calibration $R/calibration.json --psense $R/psense.json --output $R/check_report.json
