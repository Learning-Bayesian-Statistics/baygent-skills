"""Tests for bayesian-workflow/scripts/calibration_check.py.

Fast tests pin the PIT construction, the verdict logic and the CLI contract.
Tests marked ``slow`` measure false-alarm rates and power by simulation.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "bayesian-workflow/scripts/calibration_check.py"


@pytest.fixture(scope="module")
def cal():
    spec = importlib.util.spec_from_file_location("calibration_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _arrays(draws, observed, chains=1):
    """Wrap (S, n) draws and (n,) observations as chain/draw/obs DataArrays."""
    draws = np.asarray(draws)
    observed = np.asarray(observed)
    S, n = draws.shape
    predictive = xr.DataArray(
        draws.reshape(chains, S // chains, n), dims=("chain", "draw", "obs")
    )
    return predictive, xr.DataArray(observed, dims=("obs",))


# --- randomized PPC-PIT -------------------------------------------------------


def test_ppc_pit_formula(cal):
    predictive, observed = _arrays([[0.0], [1.0], [1.0], [2.0]], [1.0])
    pit = cal.compute_ppc_pit(predictive, observed, np.random.default_rng(0))
    v = np.random.default_rng(0).uniform(size=1)[0]
    assert pit.dims == ("obs",)
    assert pit.values[0] == pytest.approx((1 + v * (2 + 1)) / (4 + 1), abs=1e-12)


def test_ppc_pit_exact_half_is_not_half(cal):
    S = 4000
    draws = np.arange(S, dtype=float)[:, None]
    predictive, observed = _arrays(draws, [S / 2 - 0.5], chains=4)  # S/2 draws below
    pit = cal.compute_ppc_pit(predictive, observed, np.random.default_rng(3)).values
    assert pit[0] != 0.5
    assert 2 * abs(pit[0] - 0.5) > 0


def test_ppc_pit_seeded_and_random(cal):
    rng = np.random.default_rng(0)
    predictive, observed = _arrays(rng.normal(size=(400, 50)), rng.normal(size=50), chains=4)
    a = cal.compute_ppc_pit(predictive, observed, np.random.default_rng(7)).values
    b = cal.compute_ppc_pit(predictive, observed, np.random.default_rng(7)).values
    c = cal.compute_ppc_pit(predictive, observed, np.random.default_rng(8)).values
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


@pytest.mark.parametrize("dtype", ["bool", "uint8"])
def test_ppc_pit_bool_and_int_ties(cal, dtype):
    rng = np.random.default_rng(1)
    draws = rng.random((400, 60)) < 0.3
    observed = rng.random(60) < 0.3
    predictive, obs = _arrays(draws.astype(dtype), observed.astype(dtype), chains=2)
    pit = cal.compute_ppc_pit(predictive, obs, np.random.default_rng(5)).values
    ref_pred, ref_obs = _arrays(draws.astype(float), observed.astype(float), chains=2)
    ref = cal.compute_ppc_pit(ref_pred, ref_obs, np.random.default_rng(5)).values
    assert ((pit > 0) & (pit < 1)).all()
    np.testing.assert_array_equal(pit, ref)


def test_ppc_pit_extremes(cal):
    S = 1000
    draws = np.random.default_rng(2).normal(size=(S, 2))
    predictive, observed = _arrays(draws, [-100.0, 100.0], chains=2)
    pit = cal.compute_ppc_pit(predictive, observed, np.random.default_rng(4)).values
    assert 0 < pit[0] <= 1 / (S + 1)
    assert S / (S + 1) <= pit[1] < 1


# --- LOO-PIT ------------------------------------------------------------------


def conjugate_normal_fixture(n=200, S=1000, seed=0, chains=4, y_override=None):
    """y ~ N(mu, 1), mu ~ N(0, 10): exact posterior draws, log-lik and PPC."""
    from arviz_base import from_dict

    rng = np.random.default_rng(seed)
    y = rng.normal(0.3, 1.0, n)
    if y_override:
        for i, value in y_override.items():
            y[i] = value
    v = 1 / (1 / 100 + n)
    m = v * y.sum()
    mu = m + np.sqrt(v) * rng.normal(size=S)
    y_rep = mu[:, None] + rng.normal(size=(S, n))
    loglik = -0.5 * (y - mu[:, None]) ** 2 - 0.5 * np.log(2 * np.pi)
    shape = (chains, S // chains)
    return from_dict(
        {
            "posterior": {"mu": mu.reshape(shape)},
            "posterior_predictive": {"y": y_rep.reshape(*shape, n)},
            "log_likelihood": {"y": loglik.reshape(*shape, n)},
            "observed_data": {"y": y},
        },
        dims={"y": ["obs"]},
    )


def test_loo_pit_open_interval(cal):
    dt = conjugate_normal_fixture(y_override={0: -100.0, 1: 100.0})
    pit = cal.compute_loo_pit(dt, "y", np.random.default_rng(0)).values
    assert pit.shape == (200,)
    assert 0 < pit.min() and pit.max() < 1


def test_loo_pit_seeded(cal):
    dt = conjugate_normal_fixture()
    a = cal.compute_loo_pit(dt, "y", np.random.default_rng(1)).values
    b = cal.compute_loo_pit(dt, "y", np.random.default_rng(1)).values
    np.testing.assert_array_equal(a, b)


def test_resolve_auto_prefers_loo(cal):
    assert cal.resolve_pit_method(conjugate_normal_fixture(), "y", "auto") == "loo"


def test_resolve_auto_falls_back_to_ppc(cal):
    dt = conjugate_normal_fixture()
    del dt["log_likelihood"]
    assert cal.resolve_pit_method(dt, "y", "auto") == "ppc"


def test_resolve_loo_without_loglik_raises(cal):
    dt = conjugate_normal_fixture()
    del dt["log_likelihood"]
    with pytest.raises(ValueError, match="log_likelihood"):
        cal.resolve_pit_method(dt, "y", "loo")


def test_loo_reliability_keys(cal):
    rel = cal.loo_reliability(conjugate_normal_fixture(), "y")
    assert set(rel) == {"max_khat", "n_high_khat", "khat_threshold", "n_high_allowed", "reliable"}
    assert np.isfinite(rel["max_khat"])
    assert 0.5 < rel["khat_threshold"] <= 0.7
    assert isinstance(rel["n_high_khat"], int)


# --- verdict and assessment ---------------------------------------------------

ASSESSMENT_KEYS = {
    "uniformity_method",
    "significance_level",
    "pit_p_value",
    "coverage_p_value",
    "pit_uniformity_passed",
    "coverage_uniformity_passed",
    "pit_ecdf_inside_bands",
    "coverage_ecdf_inside_bands",
    "well_calibrated",
    "mean_coverage_deviation",
    "calibration_diagnosis",
    "pit_in_sample",
    "loo_reliability",
    "mean_pit_deviation",
}


def ppc_fixture(sd_ratio=1.0, shift=0.0, n=500, chains=4, draws=1000, seed=1, obs_shape=None):
    """Exact-null PPC data: y and y_rep share N(mu_i, 1) unless sd_ratio/shift say otherwise."""
    from arviz_base import from_dict

    rng = np.random.default_rng(seed)
    shape = obs_shape or (n,)
    mu = rng.normal(size=shape)
    y = mu + rng.normal(size=shape)
    y_rep = mu + shift + sd_ratio * rng.normal(size=(chains, draws, *shape))
    dims = ["subject", "trial"] if obs_shape else ["obs"]
    return from_dict(
        {"posterior_predictive": {"y": y_rep}, "observed_data": {"y": y}},
        dims={"y": dims},
    )


def _labelled_pit(n=100, seed=0):
    """PIT strictly inside (0.26, 0.74): raw max > 0.5 > coverage max, so a fake
    evaluator can tell the raw call from the coverage call by its values."""
    values = np.random.default_rng(seed).uniform(0.26, 0.74, n)
    return xr.DataArray(values, dims=("obs",))


def _fake_evaluator(raw, coverage):
    def fake(pit, ci_prob):
        return dict(raw) if np.max(pit) > 0.5 else dict(coverage)

    return fake


def test_calibrated_passes(cal):
    out = cal.assess_calibration(ppc_fixture(), "y", "ppc")
    assert out["well_calibrated"] is True
    assert out["calibration_diagnosis"] == "well-calibrated"


def test_under_confident_detected(cal):
    out = cal.assess_calibration(ppc_fixture(sd_ratio=1.5), "y", "ppc")
    assert out["well_calibrated"] is False
    assert out["calibration_diagnosis"].startswith("under-confident")


def test_over_confident_detected(cal):
    out = cal.assess_calibration(ppc_fixture(sd_ratio=0.67), "y", "ppc")
    assert out["well_calibrated"] is False
    assert out["calibration_diagnosis"].startswith("over-confident")


def test_ppc_under_confident_is_caveated(cal):
    out = cal.assess_calibration(ppc_fixture(sd_ratio=1.5), "y", "ppc")
    assert out["pit_in_sample"] is True
    assert out["calibration_diagnosis"].startswith("under-confident in-sample PPC-PIT")


def test_loo_under_confident_is_not_caveated(cal, monkeypatch):
    monkeypatch.setattr(
        cal,
        "evaluate_uniformity",
        _fake_evaluator(
            {"p_value": 0.5, "passed": True, "mean_delta": 0.0},
            {"p_value": 0.001, "passed": False, "mean_delta": 0.05},
        ),
    )
    out = cal.assess_calibration(conjugate_normal_fixture(), "y", "loo", pit_values=_labelled_pit())
    assert out["calibration_diagnosis"] == "under-confident (predictions too uncertain)"
    assert out["pit_in_sample"] is False


@pytest.mark.parametrize("failing", ["raw", "coverage"])
def test_verdict_requires_both(cal, monkeypatch, failing):
    ok = {"p_value": 0.6, "passed": True, "mean_delta": 0.0}
    bad = {"p_value": 0.001, "passed": False, "mean_delta": 0.0}
    raw, cov = (bad, ok) if failing == "raw" else (ok, bad)
    monkeypatch.setattr(cal, "evaluate_uniformity", _fake_evaluator(raw, cov))
    out = cal.assess_calibration(ppc_fixture(n=100, draws=100), "y", "ppc", pit_values=_labelled_pit())
    assert out["well_calibrated"] is False
    assert out["pit_p_value"] == raw["p_value"]
    assert out["coverage_p_value"] == cov["p_value"]
    assert out["pit_uniformity_passed"] is raw["passed"]
    assert out["coverage_uniformity_passed"] is cov["passed"]


def test_pass_with_drift_says_well_calibrated(cal, monkeypatch):
    ok = {"p_value": 0.6, "passed": True, "mean_delta": 0.03}
    monkeypatch.setattr(cal, "evaluate_uniformity", _fake_evaluator(ok, ok))
    out = cal.assess_calibration(ppc_fixture(n=100, draws=100), "y", "ppc", pit_values=_labelled_pit())
    assert out["well_calibrated"] is True
    assert out["calibration_diagnosis"] == "well-calibrated"


def test_missing_pot_c_fails_loudly(cal, monkeypatch):
    accessor = type(xr.Dataset().azstats)
    owner = next(c for c in accessor.__mro__ if "uniformity_test" in c.__dict__)
    monkeypatch.delattr(owner, "uniformity_test")
    with pytest.raises(RuntimeError, match=r"arviz-stats>=1\.3\.3"):
        cal.evaluate_uniformity(np.linspace(0.01, 0.99, 50), 0.99)


@pytest.mark.parametrize("scale, passed", [(1.0, True), (0.999, False)])
def test_alpha_boundary(cal, monkeypatch, scale, passed):
    alpha = 1 - 0.99
    monkeypatch.setattr(cal, "_pot_c_problem", lambda: None)  # isolate the threshold logic
    accessor = type(xr.Dataset().azstats)

    def fake_test(self, *args, **kwargs):
        return xr.Dataset({"pit": alpha * scale})

    monkeypatch.setattr(accessor, "uniformity_test", fake_test)
    assert cal.evaluate_uniformity(np.linspace(0.01, 0.99, 50), 0.99)["passed"] is passed


def test_evaluate_uniformity_detects_clumping(cal):
    clumped = np.random.default_rng(0).uniform(0.4, 0.6, 300)
    assert cal.evaluate_uniformity(clumped, 0.99)["passed"] is False
    spread = (np.arange(300) + 0.5) / 300
    assert cal.evaluate_uniformity(spread, 0.99)["passed"] is True


def test_output_key_set_ppc(cal):
    out = cal.assess_calibration(ppc_fixture(n=100, draws=100), "y", "ppc")
    assert set(out) == ASSESSMENT_KEYS
    assert out["uniformity_method"] == "pot_c"
    assert out["pit_ecdf_inside_bands"] is None and out["coverage_ecdf_inside_bands"] is None
    assert out["loo_reliability"] is None


def test_output_key_set_loo(cal):
    out = cal.assess_calibration(conjugate_normal_fixture(), "y", "loo")
    assert set(out) == ASSESSMENT_KEYS
    assert out["pit_in_sample"] is False
    assert set(out["loo_reliability"]) == {"max_khat", "n_high_khat", "khat_threshold", "n_high_allowed", "reliable"}


def test_multidim_observed(cal):
    dt = ppc_fixture(obs_shape=(10, 3), draws=200)
    pit = cal.prepare_pit_values(dt, "y", "ppc")
    assert pit.shape == (10, 3)
    out = cal.assess_calibration(dt, "y", "ppc", pit_values=pit)
    assert isinstance(out["well_calibrated"], bool)


# --- input validation ---------------------------------------------------------


@pytest.mark.parametrize("group", ["observed_data", "posterior_predictive"])
def test_nonfinite_input_rejected(cal, group):
    dt = ppc_fixture(n=20, draws=50)
    values = dt[group]["y"].values.copy()
    values.flat[0] = np.nan
    dt[group]["y"] = dt[group]["y"].copy(data=values)
    with pytest.raises(ValueError, match="finite"):
        cal.prepare_pit_values(dt, "y", "ppc")


def test_coordinate_mismatch_rejected(cal):
    dt = ppc_fixture(n=20, draws=50)
    dt["observed_data"] = dt["observed_data"].to_dataset().assign_coords(obs=np.arange(20) + 1)
    with pytest.raises(ValueError):
        cal.prepare_pit_values(dt, "y", "ppc")


@pytest.mark.parametrize("ci_prob", [0.0, 1.0, np.nan])
def test_invalid_ci_prob_rejected(cal, ci_prob):
    with pytest.raises(ValueError, match="ci_prob"):
        cal.evaluate_uniformity(np.linspace(0.01, 0.99, 50), ci_prob)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -0.1, 1.1])
def test_invalid_precomputed_pit_rejected(cal, bad):
    pit = _labelled_pit()
    pit[0] = bad
    with pytest.raises(ValueError, match="PIT"):
        cal.assess_calibration(ppc_fixture(n=100, draws=100), "y", "ppc", pit_values=pit)


# --- figures ------------------------------------------------------------------


def _capture_plot(cal, monkeypatch):
    """Wrap azp.plot_ecdf_pit so a test can see what our code handed to ArviZ."""
    captured = {}
    real = cal.azp.plot_ecdf_pit

    def wrapper(dt, **kwargs):
        captured["dt"], captured["kwargs"] = dt, kwargs
        captured["pc"] = real(dt, **kwargs)
        return captured["pc"]

    monkeypatch.setattr(cal.azp, "plot_ecdf_pit", wrapper)
    return captured


def _drawn_line(pc, var_name):
    line = pc.viz["ecdf_lines"][var_name].values
    line = line.item() if line.ndim == 0 else line.flat[0]
    return np.asarray(line.get_xdata()), np.asarray(line.get_ydata())


@pytest.mark.parametrize("coverage", [False, True])
def test_plot_receives_raw_pit_and_flag(cal, monkeypatch, tmp_path, coverage):
    captured = _capture_plot(cal, monkeypatch)
    pit = xr.DataArray(np.random.default_rng(0).uniform(size=(10, 3)), dims=("subject", "trial"))
    out = cal.save_pit_plot(pit, "y", str(tmp_path / "f.png"), coverage=coverage, ci_prob=0.99, title="t")
    assert out == str(tmp_path / "f.png") and (tmp_path / "f.png").exists()
    handed = np.asarray(captured["dt"][captured["kwargs"]["group"]]["y"].values).reshape(-1)
    np.testing.assert_array_equal(np.sort(handed), np.sort(pit.values.reshape(-1)))
    assert captured["kwargs"]["coverage"] is coverage


@pytest.mark.parametrize("coverage", [False, True])
def test_drawn_curve_matches_our_pit(cal, monkeypatch, tmp_path, coverage):
    captured = _capture_plot(cal, monkeypatch)
    raw = np.random.default_rng(1).uniform(size=300)
    cal.save_pit_plot(xr.DataArray(raw, dims=("obs",)), "y", str(tmp_path / "f.png"),
                      coverage=coverage, ci_prob=0.99, title="t")
    x, y = _drawn_line(captured["pc"], "y")
    tested = 2 * np.abs(raw - 0.5) if coverage else raw
    expected = np.searchsorted(np.sort(tested), x, side="right") / tested.size - x
    assert x.max() == pytest.approx(1.0)
    np.testing.assert_allclose(y, expected, atol=1e-9)


@pytest.mark.parametrize("coverage", [False, True])
def test_figure_has_one_title(cal, monkeypatch, tmp_path, coverage):
    # ArviZ titles the panel with the variable name; ours must replace it, not overlap it.
    captured = _capture_plot(cal, monkeypatch)
    pit = xr.DataArray(np.random.default_rng(2).uniform(size=200), dims=("obs",))
    cal.save_pit_plot(pit, "y", str(tmp_path / "f.png"), coverage=coverage, ci_prob=0.99,
                      title="y: LOO-PIT")
    fig = captured["pc"].viz["figure"].item()
    titles = [ax.get_title() for ax in fig.axes if ax.get_title()]
    if fig._suptitle is not None and fig._suptitle.get_text():
        titles.append(fig._suptitle.get_text())
    assert titles == ["y: LOO-PIT"]


def test_probe_true_on_floor_stack(cal):
    assert cal.ecdf_grid_is_unscaled() is True


def test_probe_false_skips_plot(cal, monkeypatch, tmp_path):
    monkeypatch.setattr(cal, "ecdf_grid_is_unscaled", lambda: False)
    pit = xr.DataArray(np.linspace(0.01, 0.99, 50), dims=("obs",))
    out = cal.save_pit_plot(pit, "y", str(tmp_path / "f.png"), coverage=False, ci_prob=0.99, title="t")
    assert out is None
    assert not (tmp_path / "f.png").exists()


# --- CLI contract -------------------------------------------------------------

import json
import subprocess
import sys

REPORT_KEYS = {"variable", "n_observations", "pit_method", "uniformity_method", "assessment"}


def _run_cli(*args):
    proc = subprocess.run([sys.executable, str(SCRIPT), *map(str, args)], capture_output=True, text=True)
    return proc.returncode, proc.stdout, proc.stderr


@pytest.fixture
def nc_loo(tmp_path):
    path = tmp_path / "loo.nc"
    conjugate_normal_fixture().to_netcdf(path)
    return path


@pytest.fixture
def nc_ppc(tmp_path):
    path = tmp_path / "ppc.nc"
    ppc_fixture(n=100, draws=200).to_netcdf(path)
    return path


def test_cli_ppc_end_to_end(nc_ppc, tmp_path):
    rc, out, err = _run_cli("--idata", nc_ppc, "--save-plots", "--plot-dir", tmp_path / "p")
    assert rc == 0, err
    report = json.loads(out)
    assert set(report) == REPORT_KEYS | {"plots"}
    assert report["pit_method"] == "ppc_pit"
    assert report["assessment"]["pit_in_sample"] is True
    assert set(report["plots"]) == {"pit_ecdf", "coverage"}
    assert (tmp_path / "p" / "pit_ecdf.png").exists() and (tmp_path / "p" / "pit_coverage.png").exists()


def test_cli_loo_end_to_end(nc_loo, tmp_path):
    rc, out, err = _run_cli("--idata", nc_loo, "--save-plots", "--plot-dir", tmp_path / "p")
    assert rc == 0, err
    report = json.loads(out)
    assert report["pit_method"] == "loo_pit"
    assert report["assessment"]["loo_reliability"]["khat_threshold"] > 0
    assert (tmp_path / "p" / "pit_ecdf.png").exists()
    assert (tmp_path / "p" / "pit_coverage.png").exists()


@pytest.mark.parametrize("flags, expected", [(["--pit", "ppc"], "ppc_pit"), (["--loo-pit"], "loo_pit")])
def test_cli_pit_flag_and_alias(nc_loo, flags, expected):
    rc, out, err = _run_cli("--idata", nc_loo, *flags)
    assert rc == 0, err
    assert json.loads(out)["pit_method"] == expected


def test_cli_missing_loglik_message(nc_ppc):
    rc, out, _ = _run_cli("--idata", nc_ppc, "--pit", "loo")
    assert rc == 1
    assert "pm.compute_log_likelihood(idata, model=model)" in json.loads(out)["error"]


def test_cli_n_observations_multidim(tmp_path):
    path = tmp_path / "md.nc"
    ppc_fixture(obs_shape=(10, 3), draws=200).to_netcdf(path)
    rc, out, err = _run_cli("--idata", path)
    assert rc == 0, err
    assert json.loads(out)["n_observations"] == 30


def test_cli_plot_notes_when_probe_fails(cal, nc_ppc, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cal, "ecdf_grid_is_unscaled", lambda: False)
    monkeypatch.setattr(sys, "argv", ["calibration_check.py", "--idata", str(nc_ppc),
                                      "--save-plots", "--plot-dir", str(tmp_path / "p")])
    cal.main()
    report = json.loads(capsys.readouterr().out)
    assert report["plots"] == {"pit_ecdf": None, "coverage": None}
    assert report["plot_notes"] and "arviz-stats" in report["plot_notes"][0]


def _load_check_diagnostics():
    spec = importlib.util.spec_from_file_location(
        "check_diagnostics_under_test", REPO / "bayesian-workflow/scripts/check_diagnostics.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_check_diagnostics_reads_new_json(nc_loo):
    rc, out, err = _run_cli("--idata", nc_loo)
    assert rc == 0, err
    report = _load_check_diagnostics().check_diagnostics(calibration=json.loads(out))
    assert report["calibration"]["rating"] in {"excellent", "fair", "poor"}


def test_in_sample_under_confident_rated_inconclusive(cal):
    chk = _load_check_diagnostics()
    assessment = cal.assess_calibration(ppc_fixture(sd_ratio=1.5), "y", "ppc")
    report = chk.check_diagnostics(calibration={"assessment": assessment})
    assert report["calibration"]["rating"] == "inconclusive (in-sample)"
    assert any("LOO-PIT" in step for step in chk.suggest_next_steps(report))


# --- null false-alarm and power (slow) ----------------------------------------
# Deterministic regression guards. The gate itself is the committed evidence run
# (evals/calibration-null-power/run_null_power.py: 1000 datasets per null,
# Wilson 95% upper bound < 5% for nulls, detection >= 80% for misfits).

NULL_POWER = REPO / "evals/calibration-null-power/run_null_power.py"


@pytest.fixture(scope="module")
def sims():
    spec = importlib.util.spec_from_file_location("null_power_under_test", NULL_POWER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _rate(sims, setting, reps):
    metric = sims.gated_metric(setting)
    return np.mean([sims.simulate(setting, rep)[metric] for rep in range(reps)])


@pytest.mark.slow
@pytest.mark.parametrize("setting", ["ppc_null_continuous", "ppc_null_poisson", "ppc_null_bernoulli"])
def test_ppc_exact_null_false_alarm(sims, setting):
    assert _rate(sims, setting, 200) <= 0.06


@pytest.mark.slow
@pytest.mark.parametrize("setting", ["loo_null_conjugate", "loo_null_hier_J500_n1_tau1.0", "loo_null_hier_J100_n5_tau1.0"])
def test_loo_null_false_alarm(sims, setting):
    assert _rate(sims, setting, 100) <= 0.06


@pytest.mark.slow
def test_large_n_loo_null_claims_no_misfit(sims):
    """C1: many high Pareto-k values make failures inconclusive, not misfit claims."""
    assert _rate(sims, "loo_null_hier_J5000_n1_tau1.0_S1000", 30) <= 0.06


@pytest.mark.slow
def test_allowance_null_at_moderate_high_k_share(sims):
    """n = 2000, 2 obs/group: high-k counts exceed the allowance, so failures must stay inconclusive."""
    assert _rate(sims, "loo_null_hier_J1000_n2_tau1.0", 100) <= 0.06


@pytest.mark.slow
def test_allowance_in_use_keeps_correct_models_unflagged(sims):
    """Big groups plus singletons: a handful of high-k values, inside the allowance."""
    assert _rate(sims, "loo_null_unbal_n500_s10_tau30", 100) <= 0.06


@pytest.mark.slow
def test_outlier_misfit_claimed_despite_a_few_high_k(sims):
    assert _rate(sims, "loo_power_hier_J50_n10_contam5", 30) >= 0.80


@pytest.mark.slow
@pytest.mark.parametrize(
    "setting",
    ["ppc_power_sd1.5", "ppc_power_sd0.67", "ppc_power_shift0.5", "loo_power_sigma1.5", "loo_power_sigma0.67"],
)
def test_power(sims, setting):
    assert _rate(sims, setting, 50) >= 0.80


def test_settings_registry_is_complete(sims):
    gated = {name for name, s in sims.SETTINGS.items() if s["gated"]}
    assert {"ppc_null_continuous", "loo_null_conjugate", "loo_power_sigma1.5", "loo_null_hier_J2000_n1_tau1.0",
            "loo_null_hier_J1000_n2_tau1.0", "loo_power_hier_J50_n10_contam5",
            "loo_null_unbal_n500_s10_tau30", "loo_null_unbal_n2000_s24_tau100"} <= gated
    assert not any(sims.SETTINGS[name]["gated"] for name in sims.SETTINGS if name.startswith("ppc_fitted"))


def test_failing_pot_c_points_to_the_floor(cal, monkeypatch):
    """Old arviz-stats can raise inside pot_c; the error must say how to fix it."""
    accessor = type(xr.Dataset().azstats)

    def broken(self, *args, **kwargs):
        raise ValueError("Cannot compute truncated Cauchy combination test. No p-values below 0.5 found.")

    monkeypatch.setattr(accessor, "uniformity_test", broken)
    with pytest.raises(RuntimeError, match=r"arviz-stats>=1\.3\.3.*No p-values below 0\.5"):
        cal.evaluate_uniformity(np.linspace(0.01, 0.99, 50), 0.99)


# --- regressions found in review -----------------------------------------------


@pytest.fixture(autouse=True)
def _fresh_probes(cal):
    """The behaviour probes are cached per process; reset them around each test."""
    cal._pot_c_problem.cache_clear()
    yield
    cal._pot_c_problem.cache_clear()


def test_pot_c_probe_rejects_a_divergent_implementation(cal, monkeypatch):
    accessor = type(xr.Dataset().azstats)

    def old_pot_c(self, *args, **kwargs):  # arviz-stats 1.2 scores a uniform grid differently
        return xr.Dataset({"pit": 0.37})

    monkeypatch.setattr(accessor, "uniformity_test", old_pot_c)
    with pytest.raises(RuntimeError, match=r"arviz-stats>=1\.3\.3"):
        cal.evaluate_uniformity(np.linspace(0.01, 0.99, 50), 0.99)


def test_figure_probe_rejects_rescaled_grid(cal, monkeypatch):
    accessor = type(xr.DataArray([0.1]).azstats)

    def rescaled_ecdf(self, *args, **kwargs):  # pre-1.3.3 grid: min..max divided by max
        x = np.array([0.25, 0.5, 0.75, 1.0])
        return xr.DataArray(np.stack([x, x]), dims=("plot_axis", "quantile"), coords={"plot_axis": ["x", "y"]})

    monkeypatch.setattr(accessor, "ecdf", rescaled_ecdf)
    assert cal.ecdf_grid_is_unscaled() is False


def _unreliable(cal, monkeypatch, n_high):
    monkeypatch.setattr(
        cal,
        "loo_reliability",
        lambda dt, var_name: {
            "max_khat": 1.1, "n_high_khat": n_high, "khat_threshold": 0.7,
            "n_high_allowed": 7, "reliable": n_high <= 7,
        },
    )


def test_loo_failure_with_unreliable_pareto_k_is_inconclusive(cal, monkeypatch):
    _unreliable(cal, monkeypatch, 40)
    bad = {"p_value": 0.001, "passed": False, "mean_delta": 0.0}
    monkeypatch.setattr(cal, "evaluate_uniformity", _fake_evaluator(bad, bad))
    out = cal.assess_calibration(conjugate_normal_fixture(), "y", "loo", pit_values=_labelled_pit())
    assert out["calibration_diagnosis"].startswith("inconclusive: LOO-PIT unreliable")
    chk = _load_check_diagnostics()
    report = chk.check_diagnostics(calibration={"assessment": out})
    assert report["calibration"]["rating"] == "inconclusive (LOO unreliable)"
    assert any("reloo" in step for step in chk.suggest_next_steps(report))


def test_loo_pass_with_unreliable_pareto_k_keeps_pass_with_caveat(cal, monkeypatch):
    _unreliable(cal, monkeypatch, 40)
    ok = {"p_value": 0.6, "passed": True, "mean_delta": 0.0}
    monkeypatch.setattr(cal, "evaluate_uniformity", _fake_evaluator(ok, ok))
    out = cal.assess_calibration(conjugate_normal_fixture(), "y", "loo", pit_values=_labelled_pit())
    assert out["well_calibrated"] is True
    assert out["calibration_diagnosis"].startswith("well-calibrated")
    assert "Pareto-k" in out["calibration_diagnosis"]


@pytest.mark.parametrize("shift, direction", [(0.5, "too high"), (-0.5, "too low")])
def test_location_shift_is_diagnosed_as_bias(cal, shift, direction):
    out = cal.assess_calibration(ppc_fixture(shift=shift), "y", "ppc")
    assert out["calibration_diagnosis"].startswith("location bias")
    assert direction in out["calibration_diagnosis"]
    chk = _load_check_diagnostics()
    report = chk.check_diagnostics(calibration={"assessment": out})
    assert any("location bias" in step for step in chk.suggest_next_steps(report))


def test_resolve_auto_needs_matching_draws(cal):
    dt = conjugate_normal_fixture()
    pp = dt["posterior_predictive"].to_dataset().isel(draw=slice(0, 100))
    dt["posterior_predictive"] = pp
    assert cal.resolve_pit_method(dt, "y", "auto") == "ppc"
    with pytest.raises(ValueError, match="draws"):
        cal.resolve_pit_method(dt, "y", "loo")


def test_resolve_auto_without_posterior_uses_ppc(cal):
    dt = conjugate_normal_fixture()
    del dt["posterior"]
    assert cal.resolve_pit_method(dt, "y", "auto") == "ppc"


def test_resolve_auto_ignores_loglik_for_another_variable(cal):
    dt = conjugate_normal_fixture()
    dt["log_likelihood"] = dt["log_likelihood"].to_dataset().rename({"y": "z"})
    assert cal.resolve_pit_method(dt, "y", "auto") == "ppc"


def test_cli_ci_prob_reaches_the_verdict(nc_ppc):
    rc, out, err = _run_cli("--idata", nc_ppc, "--ci-prob", "0.95")
    assert rc == 0, err
    assert json.loads(out)["assessment"]["significance_level"] == pytest.approx(0.05)


def test_cli_seed_changes_the_randomization(nc_ppc):
    p = []
    for seed in ("1", "2"):
        rc, out, err = _run_cli("--idata", nc_ppc, "--seed", seed)
        assert rc == 0, err
        p.append(json.loads(out)["assessment"]["pit_p_value"])
    assert p[0] != p[1]


def test_loo_pit_depends_on_the_seed(cal):
    dt = conjugate_normal_fixture()
    a = cal.compute_loo_pit(dt, "y", np.random.default_rng(1)).values
    b = cal.compute_loo_pit(dt, "y", np.random.default_rng(2)).values
    assert not np.array_equal(a, b)


def test_loo_under_confident_misfit_is_rated_as_misfit(cal, monkeypatch):
    _unreliable(cal, monkeypatch, 0)
    ok = {"p_value": 0.5, "passed": True, "mean_delta": 0.0}
    bad = {"p_value": 0.001, "passed": False, "mean_delta": 0.08}
    monkeypatch.setattr(cal, "evaluate_uniformity", _fake_evaluator(ok, bad))
    out = cal.assess_calibration(conjugate_normal_fixture(), "y", "loo", pit_values=_labelled_pit())
    report = _load_check_diagnostics().check_diagnostics(calibration={"assessment": out})
    assert report["calibration"]["rating"] in {"fair", "poor"}


def test_khat_threshold_depends_on_draw_count(cal):
    rel = cal.loo_reliability(conjugate_normal_fixture(S=400), "y")
    assert rel["khat_threshold"] == pytest.approx(round(1 - 1 / np.log10(400), 4))


# --- how many unreliable LOO-PIT values a failure can absorb --------------------


def contaminated_hierarchical_fixture(J=50, n=10, contam=0.05, seed=0, chains=4, draws=1000):
    """y_ij ~ N(theta_j, 1) model; the data get noise SD 5 on a ``contam`` share of points.

    Exact posterior draws under the (misspecified) model. The outliers raise a few
    Pareto-k values and make the model miscalibrated at the same time.
    """
    from arviz_base import from_dict

    rng = np.random.default_rng(seed)
    S, N = chains * draws, J * n
    g = np.repeat(np.arange(J), n)
    eps = np.where(rng.random(N) < contam, 5.0, 1.0) * rng.normal(size=N)
    y = rng.normal(0, 1.0, J)[g] + eps
    v = 1 / (1 + n)
    theta = v * np.bincount(g, y, J) + np.sqrt(v) * rng.normal(size=(S, J))
    y_rep = theta[:, g] + rng.normal(size=(S, N))
    loglik = -0.5 * (y - theta[:, g]) ** 2 - 0.5 * np.log(2 * np.pi)
    rs = lambda a: a.reshape(chains, draws, *a.shape[1:])  # noqa: E731
    return from_dict(
        {
            "posterior": {"theta": rs(theta)},
            "posterior_predictive": {"y": rs(y_rep)},
            "log_likelihood": {"y": rs(loglik)},
            "observed_data": {"y": y},
        },
        dims={"y": ["obs"]},
    )


@pytest.mark.parametrize("n, allowed", [(100, 5), (200, 7), (500, 11), (2000, 22), (5000, 35)])
def test_unreliable_allowance_scales_with_sqrt_n(cal, n, allowed):
    # An empirical calibration (see evals/calibration-null-power), not a bound.
    assert cal.unreliable_allowance(n) == allowed


def test_outlier_misfit_with_a_few_high_k_is_claimed(cal):
    dt = contaminated_hierarchical_fixture(seed=3)
    out = cal.assess_calibration(dt, "y", "loo", seed=3)
    rel = out["loo_reliability"]
    assert 1 <= rel["n_high_khat"] <= cal.unreliable_allowance(500)  # precondition
    assert out["well_calibrated"] is False
    assert not out["calibration_diagnosis"].startswith("inconclusive")
    assert "Pareto-k" in out["calibration_diagnosis"]  # the caveat still shows


def test_nonfinite_khat_counts_as_unreliable(cal, monkeypatch):
    class FakeLoo:
        pareto_k = np.array([0.1, np.nan, 0.2, np.inf])
        good_k = 0.7

    monkeypatch.setattr(cal.azs, "loo", lambda *a, **k: FakeLoo())
    rel = cal.loo_reliability(conjugate_normal_fixture(n=4, S=400), "y")
    assert rel["n_high_khat"] == 2


class _FakeLoo:
    def __init__(self, khat, good_k=0.7):
        self.pareto_k = np.asarray(khat, dtype=float)
        self.good_k = good_k


def test_allowance_counts_observations_not_draws(cal):
    rel = cal.loo_reliability(conjugate_normal_fixture(n=200, S=1000), "y")
    assert rel["n_high_allowed"] == cal.unreliable_allowance(200) == 7  # not 1000 draws (15)


@pytest.mark.parametrize("n_high, reliable", [(5, True), (6, False)])
def test_allowance_boundary_is_inclusive(cal, monkeypatch, n_high, reliable):
    khat = np.r_[np.full(n_high, 0.9), np.full(100 - n_high, 0.1)]  # n = 100, allowance 5
    monkeypatch.setattr(cal.azs, "loo", lambda *a, **k: _FakeLoo(khat))
    rel = cal.loo_reliability(conjugate_normal_fixture(n=4, S=400), "y")
    assert (rel["n_high_khat"], rel["reliable"]) == (n_high, reliable)


@pytest.mark.parametrize("khat", [[np.nan] * 4, [0.2, np.inf, 0.3, 0.1]])
def test_reliability_is_strict_json(cal, monkeypatch, khat):
    monkeypatch.setattr(cal.azs, "loo", lambda *a, **k: _FakeLoo(khat))
    rel = cal.loo_reliability(conjugate_normal_fixture(n=4, S=400), "y")
    json.dumps(rel, allow_nan=False)  # the CLI writes strict JSON


def test_pass_within_allowance_keeps_pareto_k_caveat(cal, monkeypatch):
    _unreliable(cal, monkeypatch, 3)  # within the helper's allowance of 7
    ok = {"p_value": 0.6, "passed": True, "mean_delta": 0.0}
    monkeypatch.setattr(cal, "evaluate_uniformity", _fake_evaluator(ok, ok))
    out = cal.assess_calibration(conjugate_normal_fixture(), "y", "loo", pit_values=_labelled_pit())
    assert out["calibration_diagnosis"].startswith("well-calibrated")
    assert "3 observations with Pareto-k" in out["calibration_diagnosis"]
