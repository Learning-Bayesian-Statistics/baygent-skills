"""diagnose_model.py must compute LOO with arviz-stats on both PyMC stacks.

arviz 0.23 (PyMC 5) and arviz-stats (PyMC 6) use different PSIS code, so
using each stack's own `az.loo` makes the cross-env gate compare two
estimators. Both envs carry arviz-stats >= 1.3.3, so one estimator is used.
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = REPO / "bayesian-workflow/scripts"


@pytest.fixture(scope="module")
def diagnose():
    sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location("diagnose_under_test", SCRIPTS / "diagnose_model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def saved_fit(tmp_path_factory):
    from arviz_base import from_dict

    rng = np.random.default_rng(3)
    y = rng.normal(0.3, 1.0, 80)
    v = 1 / (1 / 100 + 80)
    mu = v * y.sum() + np.sqrt(v) * rng.normal(size=(4, 250))
    loglik = -0.5 * (y - mu[..., None]) ** 2 - 0.5 * np.log(2 * np.pi)
    dt = from_dict(
        {
            "posterior": {"mu": mu},
            "log_likelihood": {"y": loglik},
            "observed_data": {"y": y},
        },
        dims={"y": ["obs"]},
    )
    path = tmp_path_factory.mktemp("fit") / "fit.nc"
    dt.to_netcdf(path)
    return path


def test_check_loo_uses_arviz_stats(diagnose, saved_fit):
    import arviz as az
    import arviz_stats as azs
    from arviz_base import convert_to_datatree

    report = diagnose.check_loo(az.from_netcdf(str(saved_fit)))
    reference = azs.loo(convert_to_datatree(str(saved_fit)), pointwise=True)
    assert report["computed"] is True
    assert report["elpd"] == pytest.approx(float(reference.elpd), abs=1e-9)
    assert report["pareto_k"]["max"] == pytest.approx(float(np.max(reference.pareto_k)), abs=1e-9)


# --- silent-failure regressions in the convergence harness -------------------


def _check_diagnostics():
    spec = importlib.util.spec_from_file_location("chk_under_test", SCRIPTS / "check_diagnostics.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _tree(posterior, sample_stats=None):
    from arviz_base import from_dict

    groups = {"posterior": posterior}
    if sample_stats is not None:
        groups["sample_stats"] = sample_stats
    return from_dict(groups)


def _low_tail_ess_draws():
    """AR(1) plus alternating spikes: bulk ESS ~250, tail ESS ~185 with 2 chains."""
    rng = np.random.default_rng(2)
    chains, draws = 2, 1000
    e = rng.normal(size=(chains, draws))
    x = e.copy()
    for t in range(1, draws):
        x[:, t] = -0.7 * x[:, t - 1] + np.sqrt(0.51) * e[:, t]
    for c in range(chains):
        for i, s in enumerate(range(50, draws, 200)):
            x[c, s : s + 20] = (-1) ** (i + 1) * (2.5 + rng.exponential(size=20))
    return x


def test_low_tail_ess_flagged(diagnose):
    import arviz_stats as azs

    dt = _tree({"theta": _low_tail_ess_draws()})
    tail = float(azs.ess(dt, method="tail")["theta"])
    assert tail < 200  # the fixture really is below 100 x chains
    conv = diagnose.check_convergence(dt)
    assert conv["ess_tail"]["ok"] is False
    assert "theta" in conv["ess_tail"]["problematic_params"]
    assert conv["all_ok"] is False
    rating, _ = _check_diagnostics()._rate_convergence(conv)
    assert rating != "excellent"


@pytest.mark.parametrize("name", ["maxdepth_reached", "reached_max_tree_depth", "reached_max_treedepth"])
def test_treedepth_saturation_flagged_under_any_sampler_name(diagnose, name):
    rng = np.random.default_rng(0)
    saturated = rng.random((2, 500)) < 0.48
    dt = _tree({"x": rng.normal(size=(2, 500))}, {name: saturated, "diverging": np.zeros((2, 500), bool)})
    conv = diagnose.check_convergence(dt)
    assert conv["treedepth"]["ok"] is False
    assert conv["treedepth"]["stat_name"] == name
    assert conv["treedepth"]["n_max"] == int(saturated.sum())
    assert conv["all_ok"] is False


def test_rhat_max_reported_when_nothing_is_flagged(diagnose):
    import arviz_stats as azs

    rng = np.random.default_rng(3)
    dt = _tree(
        {"a": rng.normal(size=(4, 500)), "b": rng.normal(size=(4, 500, 3))},
        {"diverging": np.zeros((4, 500), bool)},
    )
    conv = diagnose.check_convergence(dt)
    assert conv["rhat"]["ok"] is True
    expected = max(float(azs.rhat(dt)[v].max()) for v in ("a", "b"))
    assert conv["rhat"]["max"] == pytest.approx(expected, abs=1e-4)  # reported to 4 dp


def test_treedepth_absent_is_unknown_not_zero(diagnose):
    rng = np.random.default_rng(0)
    dt = _tree({"x": rng.normal(size=(2, 500))}, {"diverging": np.zeros((2, 500), bool)})
    conv = diagnose.check_convergence(dt)
    assert conv["treedepth"] == {"stat_name": None, "ok": None, "n_max": None, "pct": None}
    rating, issues = _check_diagnostics()._rate_convergence(conv)
    assert "max treedepth saturation" not in issues


@pytest.mark.parametrize("orient", ["index", "columns"])
def test_psense_conflict_flagged_in_either_json_orientation(orient):
    import pandas as pd

    frame = pd.DataFrame({"prior": [0.288, 0.01], "likelihood": [0.05, 0.02]}, index=["mu", "sigma"])
    payload = json.loads(frame.to_json(orient=orient))
    rating, flagged = _check_diagnostics()._rate_psense(payload)
    assert rating == "strong sensitivity"
    assert flagged == ["mu"]


def test_moderate_psense_names_the_parameters():
    # iteration-4: "moderate" with max prior CJS 0.057 printed an empty parameter list.
    chk = _check_diagnostics()
    payload = {"sigma_school": {"prior": 0.056, "likelihood": 0.099}, "mu": {"prior": 0.02, "likelihood": 0.05}}
    rating, flagged = chk._rate_psense(payload)
    assert rating == "moderate sensitivity"
    assert flagged == ["sigma_school"]
    steps = chk.suggest_next_steps({"psense": {"rating": rating, "flagged_params": flagged}})
    assert any("sigma_school" in s for s in steps)


def test_divergences_with_low_bfmi_rate_poor():
    # Funnel signature: few divergences plus low E-BFMI gave 3x-biased tails while
    # R-hat and ESS passed (iteration-4 troubleshooting run); "fair" undersold it.
    conv = {
        "all_ok": False,
        "rhat": {"ok": True, "max": 1.004, "problematic_params": []},
        "ess_bulk": {"ok": True, "problematic_params": []},
        "ess_tail": {"ok": True, "problematic_params": []},
        "divergences": {"count": 3, "pct": 0.08, "ok": False},
        "bfmi": {"ok": False, "failed_chains": [2]},
        "treedepth": {"ok": True},
    }
    rating, _ = _check_diagnostics()._rate_convergence(conv)
    assert rating == "poor"


def test_high_pareto_k_step_offers_refits_and_runs_on_both_stacks():
    # A lone observation of a group gets high k by design: refit-based LOO, not StudentT.
    chk = _check_diagnostics()
    steps = chk.suggest_next_steps({"loo": {"rating": "poor", "pareto_k": {"n_bad": 1, "n_nonfinite": 0}}})
    text = " ".join(steps)
    assert "azs.reloo" in text and "azs.loo_kfold" in text
    assert "az.loo(" not in text and "az.plot_khat(" not in text


def _healthy_conv(**overrides):
    conv = {
        "all_ok": False,
        "rhat": {"ok": True, "max": 1.002, "problematic_params": []},
        "ess_bulk": {"ok": True, "problematic_params": []},
        "ess_tail": {"ok": True, "problematic_params": []},
        "divergences": {"count": 0, "pct": 0.0, "ok": True},
        "bfmi": {"ok": True, "failed_chains": []},
        "treedepth": {"ok": True, "stat_name": "maxdepth_reached", "n_max": 0, "pct": 0.0},
    }
    conv.update(overrides)
    return conv


@pytest.mark.parametrize(
    "flag, phrase",
    [
        ({"treedepth": {"ok": False, "stat_name": "maxdepth_reached", "n_max": 1600, "pct": 40.0}}, "tree depth"),
        ({"bfmi": {"ok": False, "failed_chains": [1]}}, "E-BFMI"),
    ],
)
def test_sampler_only_flags_get_a_next_step(flag, phrase):
    # A "fair" rating ("inspect before trusting") must not come with "proceed".
    chk = _check_diagnostics()
    report = chk.check_diagnostics(diagnostics={"convergence": _healthy_conv(**flag)})
    assert report["convergence"]["rating"] != "excellent"
    steps = chk.suggest_next_steps(report)
    assert any(phrase in s for s in steps), steps
    assert not any("proceed to interpretation" in s for s in steps)


def test_single_chain_is_not_rated_excellent(diagnose):
    rng = np.random.default_rng(4)
    dt = _tree({"x": rng.normal(size=(1, 1000))}, {"diverging": np.zeros((1, 1000), bool)})
    conv = diagnose.check_convergence(dt)
    assert conv["rhat"]["ok"] is None  # R-hat needs at least two chains
    chk = _check_diagnostics()
    report = chk.check_diagnostics(diagnostics={"convergence": conv})
    assert report["convergence"]["rating"] != "excellent"
    assert "R-hat ≤ 1.01" not in report["summary"]["convergence"]


def test_missing_sample_stats_means_divergences_unknown(diagnose):
    rng = np.random.default_rng(5)
    dt = _tree({"x": rng.normal(size=(2, 500))})
    conv = diagnose.check_convergence(dt)
    assert conv["divergences"]["ok"] is None
    report = _check_diagnostics().check_diagnostics(diagnostics={"convergence": conv})
    assert report["convergence"]["rating"] != "excellent"
    assert "no divergences" not in report["summary"]["convergence"]


def test_psense_ignores_undefined_cjs():
    # A constant Deterministic gives NaN CJS, written as null in the JSON.
    payload = {"const": {"prior": None, "likelihood": None}, "mu": {"prior": 0.02, "likelihood": 0.08}}
    assert _check_diagnostics()._rate_psense(payload) == ("low sensitivity", [])
