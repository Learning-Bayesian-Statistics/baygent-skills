#!/usr/bin/env bash
# End-to-end, reproducible pipeline (fixed seeds everywhere). ~5 min on a laptop.
# Usage: PY=/path/to/env/python bash run_all.sh
set -euo pipefail
PY="${PY:-python}"
HERE="$(cd "$(dirname "$0")" && pwd)"
SKILL="${BAYESIAN_SKILL_DIR:-$(git rev-parse --show-toplevel)/bayesian-workflow}"
RES="$HERE/../house-prices-comparison"
cd "$HERE"

"$PY" -m pytest -q tests                                   # pure-logic guards first
"$PY" simulate_data.py --out "$RES/data"
"$PY" fit_models.py --data "$RES/data/houses.csv" --results "$RES"

for m in pooled hierarchical; do                            # skill harness, per model
  "$PY" "$SKILL/scripts/diagnose_model.py" --idata "$RES/$m/inference_data.nc" --output "$RES/$m/diagnostics.json"
  "$PY" "$SKILL/scripts/calibration_check.py" --idata "$RES/$m/inference_data.nc" --var-name log_price \
        --output "$RES/$m/calibration.json" --save-plots --plot-dir "$RES/$m"
  "$PY" "$SKILL/scripts/check_diagnostics.py" --diagnostics "$RES/$m/diagnostics.json" \
        --calibration "$RES/$m/calibration.json" --psense "$RES/$m/psense.json" --output "$RES/$m/check_report.json"
done

"$PY" analyze_comparison.py --data "$RES/data/houses.csv" --results "$RES"   # PSIS-LOO (+reloo) comparison
"$PY" kfold_logo.py --data "$RES/data/houses.csv" --results "$RES" --k 7     # leave-neighborhood-out
"$PY" check_logo_fold7.py --results "$RES" --fold 7                          # divergent-refit robustness
"$PY" clustered_se.py --results "$RES"                                       # neighborhood-clustered SEs
