# CLAUDE.md

## Project overview

**baygent-skills** is a collection of Agent Skills for Bayesian modeling, causal inference, and probabilistic thinking. Each skill is a self-contained subfolder following the [Agent Skills spec](https://agentskills.io/specification).

## Repo structure

```
baygent-skills/
├── bayesian-workflow/          # Shipped skill (v1.6, dual PyMC 5/6)
│   ├── SKILL.md                # Main workflow instructions
│   ├── references/             # Detailed reference docs (priors, diagnostics, sensitivity, reporting)
│   └── scripts/                # diagnose_model.py, calibration_check.py, check_diagnostics.py
├── bambi-workflow/             # Bambi 0.21-0.22 / PyMC 6; depends directly on bayesian-workflow
│   ├── SKILL.md
│   └── references/             # Formulas, families, priors, interpretation/reporting
├── examples/bambi-workflow/    # Two marimo notebooks; example-only report assembly
├── hssm-workflow/              # Flat analytical DDM; HSSM 0.7
│   ├── SKILL.md                # Direct bayesian-workflow dependency; Bambi skill optional
│   ├── references/             # Data, parameter support, native predictions and reporting
│   └── scripts/                # Strict paired RT/choice to scalar marginal PPC adapter
├── examples/hssm-workflow/     # Gated marimo notebook
├── causal-inference/           # Shipped skill (v1.2)
│   ├── SKILL.md                # Main workflow instructions (depends on bayesian-workflow)
│   ├── references/             # DAGs, quasi-experiments, structural models, refutation, reporting
│   └── scripts/                # check_refutation.py (calibrated causal language harness)
├── amortized-workflow/         # Shipped skill (v2.0, co-authored with Stefan Radev)
│   ├── SKILL.md                # Amortized Bayesian workflow with BayesFlow
│   ├── references/             # Adapters, conditioning logic, model sizes, reporting
│   └── scripts/                # check_diagnostics.py, inspect_training.py
├── evals/                         # Eval scenarios and benchmarks
│   ├── bayesian-workflow/         # 7 scenarios, 4 iterations
│   ├── bambi-workflow/            # 2 scenarios + trigger set; no agent benchmark yet
│   ├── hssm-workflow/             # Trigger set; no agent benchmark yet
│   ├── causal-inference/          # 6 scenarios
│   ├── amortized-workflow/        # 6 scenarios + trigger set + benchmark results
│   ├── calibration-null-power/    # False-alarm and power evidence for the calibration verdict
│   └── smoke/                     # Reporting-harness smoke test + cross-env (PyMC 5/6) equivalence gate
├── environment.yml             # Mamba/conda env (env name: baygent, PyMC 5)
├── environment-pymc6.yml       # Mamba/conda env (env name: baygent6, PyMC 6 / ArviZ 1.x)
├── environment-hssm.yml        # Pip requirements tested via uv; conda recipe itself untested
├── LICENSE                     # MIT
└── CLAUDE.md                   # This file
```

## Development conventions

### Python environment
- **Two envs during the PyMC 5 → 6 transition:**
  - `baygent` (PyMC 5.28 / arviz 0.23 + arviz-stats >= 1.3.3 / arviz-plots >= 1.3.2) — `environment.yml`. The **causal-inference** skill is pinned here (CausalPy caps `pymc<6`).
  - `baygent6` (PyMC 6 / arviz 1.x + arviz-stats >= 1.3.3 / arviz-plots >= 1.3.2 + pymc-extras) — `environment-pymc6.yml`. The **bayesian-workflow** scripts run on **both**; that dual run is the compatibility guarantee.
- Run `conda run -n baygent python <script>` (or `-n baygent6`). Recreate with `mamba env create -f environment.yml` / `mamba env create -f environment-pymc6.yml`
- The Bambi workflow targets Bambi 0.21 and 0.22 on PyMC 6 (`environment-pymc6.yml`); it doesn't support PyMC 5.
- The HSSM workflow targets HSSM 0.7 in its own environment, `environment-hssm.yml` (numpy<2.5). The pins were tested with uv, not with mamba.
- Never use system Python

### Skill structure
Every skill follows the Agent Skills spec:
- `SKILL.md` with YAML frontmatter (name, description, license, metadata)
- `references/` for detailed docs (plural, not `reference/`)
- `scripts/` for utility scripts
- Description must be agent-neutral (no "Claude"-specific language)

### Skill authoring heuristics
- **The `description` is the only thing the agent sees when deciding to load the skill.** Lead with what it does, then an explicit "Use when …" trigger sentence listing concrete keywords/situations. This is the single highest-leverage field.
- **Keep `SKILL.md` lean; push depth to `references/`.** The main file is the always-loaded budget — progressive disclosure, link out for detail.
- **Prefer a script over generated code for deterministic, repeated, or error-prone operations.** Scripts save tokens and run consistently; reserve inline code for one-off, model-specific logic.

### Code style
- PyMC 5+ syntax with coords and dims; the bayesian-workflow scripts are dual-compatible with PyMC 5 and 6 via capability detection (`hasattr` / try-import / field-name fallbacks), not version branches
- nutpie sampler by default; the HSSM analytical-DDM example explicitly selects HSSM's `pymc` sampler for its own scoped baseline
- Descriptive seeds: `RANDOM_SEED = sum(map(ord, "analysis-name"))`
- xarray-first for InferenceData operations

### Testing
- All evals live in `evals/`, grouped by skill
- Benchmark target: 100% with skill vs ~90% without
- Each eval has: `eval_metadata.json` (prompt + assertions), `with_skill/` and `without_skill/` outputs + grading
- **Reporting harness smoke test** (`evals/smoke/test_reporting_harness.py`): runs the bayesian diagnostics pipeline (`diagnose_model → calibration_check → check_diagnostics`) end-to-end on a tiny model and the causal `check_refutation` harness on fixtures. Run after any change to the `scripts/` of either skill — on **both** envs: `conda run -n baygent python evals/smoke/test_reporting_harness.py` and `conda run -n baygent6 python evals/smoke/test_reporting_harness.py`. Guards JSON-serializability, the diagnose→check schema contract, and refutation metric direction.
- **Calibration checks** (`evals/smoke/test_calibration_check.py`): the randomized PIT, LOO-PIT default, `pot_c` verdict, figures and CLI contract. Run on **both** envs: `python -m pytest evals/smoke/test_calibration_check.py -m "not slow"`; `-m slow` adds the null/power regression guards. The **mutation gate** `python evals/smoke/calibration_mutants.py` must kill every mutant (30: 15 pre-registered, 15 added by review) on both envs; only failing tests (pytest exit 1) count as a kill (it first checks that the unmutated copy passes). The [null/power record](evals/calibration-null-power/README.md) holds the gated false-alarm and power evidence; rerun `run_null_power.py` after any change to the verdict path.
- **Cross-env equivalence gate** (`evals/smoke/cross_env_equivalence.py`): feeds the same fixtures (healthy, pathological, borderline) to PyMC 5 and PyMC 6 and runs the automatic calibration method on both. Strict convergence/calibration verdicts, the calibration method, structural flags, summaries and non-LOO actions must agree; calibration p-values must agree to 1e-6 and raw diagnostics within tolerance. Run: `python evals/smoke/cross_env_equivalence.py` (conda envs; skips loudly if `baygent6` is absent, fails with `--require-both`), or `--interpreters PY5 PY6` for uv environments. See the [compatibility record](evals/benchmark-pymc6-dual-compat.md). Run after changes to the Bayesian scripts.

- **Bambi integration smoke:** in the modern environment, install `pytest` and run `python -m pytest evals/smoke/test_bambi_workflow.py`. Both marimo notebooks execute with small budgets and exercise the unchanged shared diagnostics/report pipeline. Numerical health is not a smoke assertion. Use `marimo check --strict examples/bambi-workflow/gaussian_regression.py examples/bambi-workflow/hierarchical_bernoulli.py` for notebook structure.
- **HSSM workflow checks:** run `python -m pytest evals/smoke/test_hssm*.py` in the separate HSSM environment (`environment-hssm.yml`). They cover the adapter/CLI, the notebook's summaries and execution gates, report failures, and the example's densities. Ordinary checks do not fit; `BAYGENT_TEST_HSSM=1` opts into the full notebook run.
