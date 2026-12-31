#!/usr/bin/env bash
# Reproduce the whole analysis end to end (≈3-4 min on a laptop).
# usage: PY=/path/to/env/bin/python ./run_all.sh
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
SK=${SK:-$(git rev-parse --show-toplevel)/bayesian-workflow/scripts}
R=churn-logistic

$PY -m pytest tests -q -p no:cacheprovider          # pure-logic unit tests
$PY generate_data.py                                 # synthetic data + ground truth
$PY 01_eda.py                                        # EDA + 80/20 split
$PY 02_prior_predictive.py                           # prior predictive (Normal(0,1.5) vs Normal(0,1))
for s in linear logtenure; do
  $PY 03_fit.py $s                                   # nutpie, 4 chains, low-rank mass matrix
  $PY $SK/diagnose_model.py --idata $R/$s/inference_data.nc --output $R/$s/diagnostics.json
  $PY $SK/calibration_check.py --idata $R/$s/inference_data.nc --var-name churned \
      --output $R/$s/calibration.json --save-plots --plot-dir $R/$s
done
$PY 04_criticism.py                                  # summaries, PPCs, grouped PPC, LOO compare, psense
for s in linear logtenure; do
  $PY $SK/check_diagnostics.py --diagnostics $R/$s/diagnostics.json --calibration $R/$s/calibration.json \
      --psense $R/$s/psense.json --output $R/$s/check_report.json
done
$PY 05_heldout_and_predictions.py                    # held-out scores, effects, profiles
$PY 06_recovery.py                                   # ground-truth recovery (synthetic data only)
$PY checks/rank_seed_check.py 2>&1 | grep -v -E '^\s*$|Sampling|NUTS' | tee checks/rank_seed_check.txt  # seed robustness

# Canonical report names for the FINAL (log-tenure) model in the slug root
for f in model_graph.png trace.png forest.png posterior_predictive.png pit_ecdf.png pit_coverage.png \
         psense.png summary.csv diagnostics.json calibration.json psense.json check_report.json; do
  cp $R/logtenure/$f $R/$f
done
echo "done"
