# Bambi examples

Two narrated **marimo notebooks** exercise the initial skill from model design
through a response-scale answer and the shared Bayesian report:

- [Gaussian regression](gaussian_regression.py): explicit priors and the expected
  outcome difference between exposure +0.5 and −0.5. A final slider explores
  predictions without refitting.
- [Hierarchical Bernoulli survey](hierarchical_bernoulli.py): unequal region sizes,
  verified low-income reference coding, and a support probability for a 40-year-old
  urban respondent with medium income in an observed region. Final age/region
  controls recompute predictions from a copy of the fit.

Both generate deterministic synthetic data; neither supplies evidence about a
real population. Modeling and sampling remain visible in notebook cells.
`example_support.py` only assembles plots, artifacts and the shared report. It
uses the existing `bayesian-workflow/scripts` and report template in this checkout;
it is **not** a dependency of the independently installed Bambi skill.

## Environment

Use Python 3.12 and the modern [environment-pymc6.yml](../../environment-pymc6.yml):

```bash
mamba env create -f environment-pymc6.yml
conda activate baygent6
```

Or with uv, from the repository root:

```bash
uv venv --python 3.12 /path/to/baygent-bambi-env
uv pip install --python /path/to/baygent-bambi-env/bin/python \
  'bambi>=0.21,<0.23' 'pymc>=6.3,<7' 'arviz>=1.3,<2' 'arviz-stats>=1.3.3,<2' \
  'arviz-plots>=1.3.2,<2' nutpie 'marimo>=0.24.2,<0.27' netcdf4 h5netcdf pytest
source /path/to/baygent-bambi-env/bin/activate
```

The model graph needs Graphviz's `dot`. The conda recipe includes it; with uv,
install it with your system package manager (`brew install graphviz` on macOS).
Each run writes its package versions to `versions.json`.

## Run and inspect

```bash
marimo edit examples/bambi-workflow/gaussian_regression.py
marimo edit examples/bambi-workflow/hierarchical_bernoulli.py
```

A normal run uses 1,000 tuning and 1,000 retained draws per chain, with Bambi's
normal chain selection. Each notebook saves immediately after sampling as
`results/<analysis>/posterior.nc`, then saves the completed original-data
predictive/log-density artifact as `inference_data.nc`. The report and figures
live beside it. `BAYGENT_OUTPUT_ROOT=/another/folder` changes the results root;
rerunning a notebook overwrites its own outputs.

To run without the editor and export a static HTML view:

```bash
mkdir -p examples/bambi-workflow/results
marimo export html examples/bambi-workflow/gaussian_regression.py \
  -o examples/bambi-workflow/results/gaussian_regression.html
marimo export html examples/bambi-workflow/hierarchical_bernoulli.py \
  -o examples/bambi-workflow/results/hierarchical_bernoulli.html
```

Use `--force` to replace an existing export. Static HTML preserves the executed
view; use the live notebook for reactive controls. Generated result folders are
ignored by Git.

## Validation and limits

```bash
python -m pytest evals/smoke/test_bambi_workflow.py evals/smoke/test_bambi_reporting.py
marimo check --strict examples/bambi-workflow/gaussian_regression.py \
  examples/bambi-workflow/hierarchical_bernoulli.py
```

The smoke suite executes both notebooks with `BAYGENT_SMOKE=1` (150 tuning and
150 retained draws, two chains) in a temporary output folder. It checks numerical
prediction and density semantics, category encoding, saved coordinates, shared
assessments and report artifacts. It deliberately does not demand healthy
convergence from that small budget.

Bambi's default saved intercept coordinates and omitted group offsets can
make `compute_log_prior` incomplete or inconsistent. These examples explicitly
scale predictors, set `center_predictors=False`, and retain offsets with
`omit_offsets=False`. The suite verifies every free-variable prior density
against its declared Normal/HalfNormal density. See the skill's
[prior reference](../../bambi-workflow/references/priors-in-bambi.md).

The survey is sensitive to the prior on the regional standard deviation; a real
analysis would compare the requested probability under an alternate prior.
Synthetic data do not justify priors for a real survey.
