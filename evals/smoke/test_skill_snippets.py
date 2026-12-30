"""Every Python snippet in the bayesian-workflow skill must run on both stacks.

Blocks of one file run in order in a shared namespace that starts from
`snippet_prelude.build()`. A fragment that creates random variables without its
own `pm.Model` runs inside a throwaway model context. A block may opt out only
with a stated reason, on the line right above its fence:

    <!-- snippet: skip reason="..." -->
"""

import os
import re
import sys
import traceback
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SKILL = REPO / "bayesian-workflow"
DOCS = [SKILL / "SKILL.md", *sorted((SKILL / "references").glob("*.md"))]
SKIP = re.compile(r'<!--\s*snippet:\s*skip\s+reason="([^"]+)"\s*-->')
# Docs whose snippets start right after sampling (they compute log_likelihood/log_prior).
FRESH_FIT_DOCS = {"sensitivity.md"}
CREATES_RV = re.compile(r"pm\.[A-Z]\w*\(\s*[\"']")


def extract_blocks(path: Path) -> list[dict]:
    """Python fenced blocks with their line number and skip reason, in order."""
    lines = path.read_text().splitlines()
    blocks, i = [], 0
    while i < len(lines):
        if lines[i].strip() == "```python":
            start = i + 1
            j = start
            while lines[j].strip() != "```":
                j += 1
            previous = next((line for line in reversed(lines[:i]) if line.strip()), "")
            match = SKIP.search(previous)
            blocks.append(
                {"line": start, "code": "\n".join(lines[start:j]), "skip": match.group(1) if match else None}
            )
            i = j
        i += 1
    return blocks


def needs_model_context(code: str) -> bool:
    has_own_context = "pm.Model(" in code or re.search(r"^\s*with\s", code, flags=re.M)
    return bool(CREATES_RV.search(code)) and not has_own_context


@pytest.fixture(scope="module")
def prelude(tmp_path_factory):
    sys.path.insert(0, str(Path(__file__).parent))
    workdir = tmp_path_factory.mktemp("snippets")
    cwd = os.getcwd()
    os.chdir(workdir)
    import snippet_prelude

    namespace = snippet_prelude.build()
    yield snippet_prelude, namespace
    os.chdir(cwd)


@pytest.mark.parametrize("doc", DOCS, ids=lambda p: p.name)
def test_snippets_run(prelude, doc):
    module, base = prelude
    namespace = dict(base)
    if doc.name in FRESH_FIT_DOCS:
        namespace["idata"] = base["idata_fresh"]
    failures, ran = [], 0
    with module.capped_sampling():
        for block in extract_blocks(doc):
            if block["skip"]:
                continue
            code = block["code"]
            if needs_model_context(code):
                code = "with pm.Model(coords=coords):\n" + "\n".join("    " + line for line in code.splitlines())
            try:
                exec(compile(code, f"{doc.name}:{block['line']}", "exec"), namespace)
                ran += 1
            except Exception:  # noqa: BLE001 -- report every failing block
                failures.append(f"{doc.name}:{block['line']}: {traceback.format_exc(limit=1).strip().splitlines()[-1]}")
            finally:
                module.plt.close("all")
    assert not failures, "\n".join(failures)


def test_skips_carry_reasons():
    for doc in DOCS:
        text = doc.read_text()
        assert text.count("snippet: skip") == len(SKIP.findall(text)), f"{doc.name}: skip marker without reason"


INTERVAL_TEXTS = [
    SKILL / "SKILL.md",
    SKILL / "README.md",
    *sorted((SKILL / "references").glob("*.md")),
    REPO / "README.md",
    REPO / "causal-inference" / "SKILL.md",
    *sorted((REPO / "causal-inference" / "references").glob("*.md")),
]


@pytest.mark.parametrize("path", INTERVAL_TEXTS, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_intervals_follow_arviz_defaults(path):
    """Intervals follow ArviZ's defaults (89% ETI); no text prescribes a 94% HDI."""
    text = path.read_text()
    assert not re.search(r"94\s?%|hdi_prob=0\.94|ci_prob=0\.94|hdi_(3|97)%", text), path


def test_documented_low_rank_call_activates_low_rank_adaptation():
    """SKILL.md's nutpie kwargs must switch on low-rank adaptation on PyMC 5 and 6.

    (`nuts={"adaptation": "low_rank"}` is silently ignored on PyMC 5, and nutpie
    deprecates the old `low_rank_modified_mass_matrix` alias on both stacks.)
    """
    import warnings

    import numpy as np
    import pymc as pm

    text = (SKILL / "SKILL.md").read_text()
    call = 'nuts_sampler_kwargs={"adaptation": "low_rank"}'
    assert call in text and '"low_rank_modified_mass_matrix": True' not in text
    assert "## Sampling" in text
    with warnings.catch_warnings(record=True) as caught, pm.Model():
        warnings.simplefilter("always")
        pm.MvNormal("z", mu=np.zeros(2), cov=np.array([[1, 0.95], [0.95, 1]]))
        idata = pm.sample(
            nuts_sampler="nutpie",
            nuts_sampler_kwargs={"adaptation": "low_rank"},
            draws=100, tune=100, chains=2, progressbar=False, random_seed=1,
        )
    assert "num_eigenvalues" in idata["sample_stats"].data_vars
    assert not [w for w in caught if "low_rank_modified_mass_matrix" in str(w.message)]


def test_hierarchical_psense_example_scales_only_top_level_priors():
    """var_names filters what is reported; prior_var_names picks the priors that get scaled.

    Scaling a non-centered model's Normal(0, 1) offsets rescales the group spread,
    so the group SD gets a spurious prior-sensitivity flag (two iteration-4 runs:
    CJS 0.28 and 0.62, against about 0.02-0.06 with top-level priors only).
    """
    blocks = [b["code"] for b in extract_blocks(SKILL / "references" / "sensitivity.md")]
    calls = [b for b in blocks if "psense_summary(" in b and "prior_var_names=" in b]
    assert calls, "sensitivity.md must show psense_summary(..., prior_var_names=...)"
    assert any('"sigma_global"' in b and '"mu_raw"' not in b for b in calls)


def test_pymc6_low_rank_spelling_is_documented_and_silent():
    """On PyMC 6 the kwargs form warns (deprecated); the documented PyMC 6 spelling must not."""
    import warnings

    import numpy as np
    import pymc as pm

    if int(pm.__version__.split(".")[0]) < 6:
        pytest.skip("PyMC 6 spelling; on PyMC 5 nuts={...} is silently ignored")
    text = (SKILL / "SKILL.md").read_text()
    assert '| Low-rank mass matrix (nutpie) | `nuts={"adaptation": "low_rank"}`' in text
    with warnings.catch_warnings(record=True) as caught, pm.Model():
        warnings.simplefilter("always")
        pm.MvNormal("z", mu=np.zeros(2), cov=np.array([[1, 0.95], [0.95, 1]]))
        idata = pm.sample(
            nuts_sampler="nutpie", nuts={"adaptation": "low_rank"},
            draws=100, tune=100, chains=2, progressbar=False, random_seed=1,
        )
    assert "num_eigenvalues" in idata["sample_stats"].data_vars
    assert not [w for w in caught if issubclass(w.category, FutureWarning)]
