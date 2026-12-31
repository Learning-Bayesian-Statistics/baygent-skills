# HSSM analytical DDM example

[analytical_ddm.py](analytical_ddm.py) is a narrated **marimo notebook** for a
flat analytical DDM. It covers explicit priors, positive reaction times in
seconds, declared choices −1/+1, native HSSM predictions, choice proportions and
conditional RT quantiles, and baygent's shared diagnostic report.

This is one synthetic teaching dataset, not a parameter-recovery experiment.
No agent evaluation of the skill has been run yet.

## Open without running

Use the separate [environment-hssm.yml](../../environment-hssm.yml): HSSM 0.7
needs NumPy below 2.5, so the Bambi example environment doesn't work here.

```bash
mamba env create -f environment-hssm.yml
conda activate baygent-hssm
marimo edit examples/hssm-workflow/analytical_ddm.py
```

The pins were tested with uv on Python 3.12 (macOS arm64) and a system Graphviz,
not with mamba. With uv, install the packages listed under `pip:` in that file.

Opening the notebook leaves it in preview mode. Its run button explicitly opts
into generating the teaching data and prior predictions. A second button
continues to fitting after the reader reviews the prior checks. The final choice
selector only filters an already computed diagnostic table; it never refits.

## Run or export

For an explicitly requested command-line run/export, set `BAYGENT_RUN_HSSM=1`:

```bash
mkdir -p examples/hssm-workflow/results
BAYGENT_RUN_HSSM=1 marimo export html examples/hssm-workflow/analytical_ddm.py \
  -o examples/hssm-workflow/results/analytical_ddm.html
```

This explicit command-line opt-in runs the whole workflow, bypassing both
interactive review buttons; inspect its saved prior checks when assessing the run.
It is a real computation: 300 generated trials, four chains, 1,000 tuning and
1,000 retained draws per chain, using HSSM's `pymc` sampler and one process.
The environment variable is off by default. Use `--force` to replace an export.
`BAYGENT_OUTPUT_ROOT=/another/folder` changes the results root; rerunning writes
to the same analysis folder. Generated results are gitignored.

The notebook checkpoints immediately after sampling. The completed artifact
retains one joint RT/choice response and one joint log-likelihood per trial.
The non-decision-time prior has an explicitly data-informed upper
bound below the minimum RT; power-sensitivity checks do not assess changes to
that support policy.

## Report and artifact contract

`hssm_example_support.py` only assembles example plots and the canonical report.
The standalone installed skill does not depend on this notebook or helper.
The installed [RT/choice adapter](../../hssm-workflow/scripts/prepare_rt_choice.py)
validates the paired artifact and writes two scalar PPC views:

```text
results/analytical-ddm/
  posterior.nc                 # immediate fit checkpoint
  inference_data.nc            # original joint response, PPC and joint densities
  prior_data.nc
  data.csv
  domain_checks.csv            # choice rates and conditional RT quantiles
  summary.csv
  diagnostics.json             # shared convergence + joint-trial LOO
  psense.json
  check_report.json            # shared convergence/LOO/sensitivity assessment
  report.md                    # canonical sections, actual results when run
  model_graph.png
  prior_predictive.png
  posterior_predictive.png
  quantile_probability.png
  trace.png
  forest.png
  psense.png
  calibration/
    manifest.json
    rt/                        # scalar marginal RT in seconds
      inference_data.nc
      calibration.json
      check_report.json
      pit_ecdf.png
      pit_coverage.png
    choice/                    # scalar event response == +1; same filenames
```

Shared helpers assess each scalar margin independently. The scalar artifacts
omit the joint log-likelihood, so they must not be used for marginal LOO-PIT.
Passing both fitted-data PPC-PIT checks does not establish joint, conditional,
or held-out calibration; the choice/conditional-RT checks supply separate domain
evidence. No diagnostic rating is reimplemented. Two legacy template
explanations are adjusted for modern draw-order trace plots and the distinction
between PIT location patterns and coverage direction. The report and notebook
translate shared ratings into HSSM-specific next steps; the raw shared output
is preserved in JSON.

## Checks and remaining evaluations

Static checks do not execute the notebook:

```bash
marimo check --strict examples/hssm-workflow/analytical_ddm.py
ruff check hssm-workflow/scripts examples/hssm-workflow evals/smoke/test_hssm*.py
ruff format --check hssm-workflow/scripts examples/hssm-workflow evals/smoke/test_hssm*.py
```

Run the maintained software checks in the HSSM environment:

```bash
python -m pytest -q evals/smoke/test_hssm*.py
```

These cover our adapter/CLI, domain summaries, execution gates, report failures,
and the example's declared priors/support and joint-likelihood handoff. The
density check compares HSSM with the independent `hddm-wfpt` package. Ordinary checks do not fit a model; `BAYGENT_TEST_HSSM=1` opts into a
full notebook run.
