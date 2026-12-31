"""Literal-array domain summaries and fail-closed notebook execution gates.

These tests never call a simulator, construct an HSSM model, or run MCMC.
Named marimo cells keep the tested calculations in the readable example;
all external execution boundaries use explicit sentinels or literal fixtures.
"""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import xarray as xr

mo = pytest.importorskip("marimo")

REPO = Path(__file__).resolve().parents[2]
NOTEBOOK = REPO / "examples" / "hssm-workflow" / "analytical_ddm.py"
RESPONSE = "rt,response"
EVENT = "rt,response_dim"


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def notebook(monkeypatch):
    # Loading the source registers cells; app.run/Cell.run controls execution.
    module = _load(NOTEBOOK, "hssm_notebook_contract_source")
    monkeypatch.setitem(sys.modules, module.__name__, module)
    original_path = sys.path.copy()
    yield module
    sys.path[:] = original_path
    plt.close("all")


@pytest.fixture
def adapter():
    return _load(
        REPO / "hssm-workflow" / "scripts" / "prepare_rt_choice.py",
        "hssm_notebook_response_adapter",
    )


@pytest.fixture
def observed():
    return pd.DataFrame({"rt": [1.0, 3.0, 2.0, 4.0], "response": [-1, -1, 1, 1]})


def _tree(values, group="posterior_predictive"):
    values = np.asarray(values, dtype=float)
    return xr.DataTree.from_dict(
        {
            group: xr.Dataset(
                {RESPONSE: (("chain", "draw", "__obs__", EVENT), values)},
                coords={
                    "chain": np.arange(values.shape[0]) + 5,
                    "draw": np.arange(values.shape[1]) + 11,
                    "__obs__": np.arange(values.shape[2]) + 100,
                    EVENT: [0, 1],
                },
            )
        }
    )


@pytest.fixture
def predictive():
    # Four replicates intentionally have unequal numbers of each choice:
    # +1 proportions 1/2, 1/4, 0, 1. The missing-choice replicates must
    # remain in these proportions but not acquire fabricated RT quantiles.
    return _tree(
        [
            [
                [[1, -1], [3, -1], [2, 1], [4, 1]],
                [[6, -1], [8, -1], [10, -1], [20, 1]],
            ],
            [
                [[2, -1], [4, -1], [6, -1], [8, -1]],
                [[10, 1], [20, 1], [30, 1], [40, 1]],
            ],
        ]
    )


def _summarizer(notebook, adapter, data):
    _, definitions = notebook.define_domain_checks.run(
        data=data, np=np, pd=pd, response_components=adapter.response_components
    )
    return definitions["choice_rt_checks"]


def test_domain_quantities_match_hand_calculated_replicates(
    notebook, adapter, observed, predictive
):
    original = predictive.copy(deep=True)
    original_data = observed.copy(deep=True)
    result = _summarizer(notebook, adapter, observed)(
        predictive, "posterior_predictive"
    )
    # Columns are observed, replicate mean, central 89% endpoints. These
    # constants are calculated from the literal per-replicate values above,
    # without calling the implementation's percentile routine for expected values.
    expected = {
        (-1, "choice proportion"): [0.5, 0.5625, 0.0825, 0.95875],
        (1, "choice proportion"): [0.5, 0.4375, 0.04125, 0.9175],
        (-1, "RT q=0.1 (s)"): [1.2, 3.4, 1.354, 5.982],
        (-1, "RT q=0.5 (s)"): [2.0, 5.0, 2.33, 7.67],
        (-1, "RT q=0.9 (s)"): [2.8, 6.6, 3.306, 9.358],
        (1, "RT q=0.1 (s)"): [2.2, 35.2 / 3, 3.388, 19.23],
        (1, "RT q=0.5 (s)"): [3.0, 16.0, 4.87, 24.45],
        (1, "RT q=0.9 (s)"): [3.8, 60.8 / 3, 5.582, 35.13],
    }
    indexed = result.set_index(["choice", "quantity"])
    assert set(indexed.index) == set(expected)
    for key, values in expected.items():
        row = indexed.loc[key]
        np.testing.assert_allclose(
            row[["observed", "predicted_mean", "lower_89", "upper_89"]].to_numpy(
                dtype=float
            ),
            values,
            rtol=1e-12,
            atol=1e-12,
        )
        assert row.total_replicates == 4
        assert row.replicates_with_quantity == (
            4 if key[1] == "choice proportion" else 3
        )
        assert row.stage == "posterior_predictive"
    # Pooling the seven +1 RTs would instead produce median 20. The mean
    # of the three replicate medians is 16, with three equally weighted draws.
    assert indexed.loc[(1, "RT q=0.5 (s)"), "predicted_mean"] != 20.0
    xr.testing.assert_identical(predictive, original)
    pd.testing.assert_frame_equal(observed, original_data)


def test_domain_summary_preserves_named_axes_and_group_identity(
    notebook, adapter, observed, predictive
):
    summarize = _summarizer(notebook, adapter, observed)
    expected = summarize(predictive, "posterior_predictive")
    transposed = _tree(
        predictive["posterior_predictive"][RESPONSE].values, "prior_predictive"
    )
    transposed["prior_predictive"][RESPONSE] = transposed["prior_predictive"][
        RESPONSE
    ].transpose(EVENT, "__obs__", "draw", "chain")
    result = summarize(transposed, "prior_predictive")
    pd.testing.assert_frame_equal(
        result.drop(columns="stage"), expected.drop(columns="stage")
    )
    assert result.stage.eq("prior_predictive").all()


def test_one_replicate_keeps_literal_quantiles_and_degenerate_interval(
    notebook, adapter, observed
):
    result = _summarizer(notebook, adapter, observed)(
        _tree([[[[1, -1], [3, -1], [2, 1], [4, 1]]]]), "posterior_predictive"
    )
    np.testing.assert_allclose(result.predicted_mean, result.observed)
    np.testing.assert_allclose(result.lower_89, result.observed)
    np.testing.assert_allclose(result.upper_89, result.observed)
    assert result.replicates_with_quantity.eq(1).all()
    assert result.total_replicates.eq(1).all()


@pytest.mark.parametrize("absent", [-1, 1])
def test_all_absent_predictive_choice_fails_explicitly(
    notebook, adapter, observed, predictive, absent
):
    predictive["posterior_predictive"][RESPONSE].loc[{EVENT: 1}] = -absent
    with pytest.raises(
        ValueError, match=f"No predictive replicate contains choice {absent}"
    ):
        _summarizer(notebook, adapter, observed)(predictive, "posterior_predictive")


@pytest.mark.parametrize("absent", [-1, 1])
def test_missing_observed_choice_has_an_explicit_failure(
    notebook, adapter, observed, predictive, absent
):
    observed["response"] = -absent
    with pytest.raises(ValueError, match=f"No observed trials contain choice {absent}"):
        _summarizer(notebook, adapter, observed)(predictive, "posterior_predictive")


def test_predictive_trial_count_must_match_data(
    notebook, adapter, observed, predictive
):
    predictive["posterior_predictive"] = predictive["posterior_predictive"].isel(
        __obs__=[0, 1, 2]
    )
    with pytest.raises(ValueError, match="one predicted response per observed trial"):
        _summarizer(notebook, adapter, observed)(predictive, "posterior_predictive")


@pytest.mark.parametrize("invalid", [0.0, -999.0, float("nan")])
def test_domain_summary_cannot_hide_invalid_rt(
    notebook, adapter, observed, predictive, invalid
):
    predictive["posterior_predictive"][RESPONSE].values[0, 0, 0, 0] = invalid
    with pytest.raises(ValueError, match="finite positive RTs"):
        _summarizer(notebook, adapter, observed)(predictive, "posterior_predictive")


def _forbidden(name):
    return Mock(side_effect=AssertionError(f"Forbidden execution boundary: {name}"))


def test_nondefault_sample_labels_survive_density_recomputation(observed):
    """A thinned or relabeled posterior keeps its labels and its density values."""
    hssm = pytest.importorskip("hssm")
    pm = pytest.importorskip("pymc")
    model = hssm.HSSM(
        data=observed[["rt", "response"]],
        model="ddm",
        loglik_kind="analytical",
        choices=[-1, 1],
        p_outlier=None,
    )
    draws = {"v": [0.2, 0.9], "a": [1.0, 1.4], "z": [0.4, 0.6], "t": [0.05, 0.1]}

    def densities(labels):
        posterior = xr.Dataset(
            {name: (("chain", "draw"), [values]) for name, values in draws.items()},
            coords={"chain": [labels[0]], "draw": labels[1]},
        )
        tree = xr.DataTree.from_dict({"posterior": posterior})
        tree = model.log_likelihood(dt=tree, inplace=False)
        pm.stats.compute_log_prior(tree, model=model.pymc_model, progressbar=False)
        return tree

    default, relabeled = densities((0, [0, 1])), densities((7, [5, 15]))
    for group in ("log_likelihood", "log_prior"):
        for name in default[group].data_vars:
            values = relabeled[group][name]
            assert values.draw.values.tolist() == [5, 15]
            assert values.chain.values.tolist() == [7]
            np.testing.assert_allclose(values.values, default[group][name].values)


@pytest.mark.parametrize("flag", [None, "0", "true"])
def test_default_preview_runs_no_modeling_and_creates_no_results(
    notebook, monkeypatch, tmp_path, flag
):
    if flag is None:
        monkeypatch.delenv("BAYGENT_RUN_HSSM", raising=False)
    else:
        monkeypatch.setenv("BAYGENT_RUN_HSSM", flag)
    output_root = tmp_path / "results-that-must-not-exist"
    monkeypatch.setenv("BAYGENT_OUTPUT_ROOT", str(output_root))
    fake_hssm = ModuleType("hssm")
    fake_hssm.simulate_data = _forbidden("simulation")
    fake_hssm.HSSM = _forbidden("model construction")
    fake_hssm.Param = _forbidden("parameter construction")
    fake_hssm.Prior = _forbidden("prior construction")
    fake_helper = ModuleType("hssm_example_support")
    fake_helper.result_directory = _forbidden("output directory creation")
    fake_helper.write_report = _forbidden("report writing")
    monkeypatch.setitem(sys.modules, "hssm", fake_hssm)
    monkeypatch.setitem(sys.modules, "hssm_example_support", fake_helper)
    _, definitions = notebook.app.run()
    assert not {"data", "model", "prior", "idata", "posterior", "output_dir"} & set(
        definitions
    )
    assert not output_root.exists()
    for boundary in (
        fake_hssm.simulate_data,
        fake_hssm.HSSM,
        fake_hssm.Param,
        fake_hssm.Prior,
        fake_helper.result_directory,
        fake_helper.write_report,
    ):
        boundary.assert_not_called()


def test_starting_an_opted_in_run_initializes_outputs_before_simulation(
    notebook, tmp_path
):
    calls = []

    def start_output(slug):
        calls.append(("output", slug))
        return tmp_path

    def stop_at_simulation(**kwargs):
        calls.append(("simulation", kwargs["model"]))
        raise AssertionError("Reached the simulation boundary without running it")

    with pytest.raises(AssertionError, match="simulation boundary"):
        notebook.generate_teaching_data.run(
            hssm=SimpleNamespace(simulate_data=stop_at_simulation),
            mo=mo,
            np=np,
            os=SimpleNamespace(environ={"BAYGENT_RUN_HSSM": "1"}),
            pd=pd,
            result_directory=start_output,
            run_workflow=SimpleNamespace(value=False),
            version=lambda name: "0.7.0" if name == "hssm" else "test-fixture",
        )
    assert calls == [("output", "analytical-ddm"), ("simulation", "ddm")]


def test_prior_only_activation_still_blocks_fit(notebook, adapter, observed, tmp_path):
    literal_data = pd.concat([observed] * 3, ignore_index=True)
    simulation_boundary = Mock(return_value=literal_data.copy(deep=True))
    _, generation = notebook.generate_teaching_data.run(
        hssm=SimpleNamespace(simulate_data=simulation_boundary),
        mo=mo,
        np=np,
        os=SimpleNamespace(environ={}),
        pd=pd,
        result_directory=lambda slug: tmp_path,
        run_workflow=SimpleNamespace(value=True),
        version=lambda name: "0.7.0" if name == "hssm" else "test-fixture",
    )
    simulation_boundary.assert_called_once()  # Returns literal rows, never a simulator.
    assert (tmp_path / "data.csv").exists()
    data = generation["data"]
    summarize = _summarizer(notebook, adapter, data)
    prior_literal = _tree([[data[["rt", "response"]].to_numpy()]], "prior_predictive")
    model = SimpleNamespace(
        sample_prior_predictive=Mock(return_value=prior_literal),
        sample=_forbidden("MCMC"),
        save_model=_forbidden("checkpoint"),
    )
    plot_boundary = Mock()
    _, predictions = notebook.prepare_prior_predictions.run(
        RANDOM_SEED=generation["RANDOM_SEED"],
        choice_rt_checks=summarize,
        data=data,
        hssm=SimpleNamespace(plotting=SimpleNamespace(plot_predictive=plot_boundary)),
        mo=mo,
        model=model,
        np=np,
        plt=plt,
    )
    model.sample_prior_predictive.assert_called_once()
    plot_boundary.assert_called_once()
    assert len(predictions["prior_checks"]) == 8
    assert "descriptive comparisons" in predictions["prior_assessment"]
    assert predictions["prior_review"].value is False
    _, fit = notebook.fit_ddm.run(
        RANDOM_SEED=generation["RANDOM_SEED"],
        mo=mo,
        model=model,
        os=SimpleNamespace(environ={}),
        output_dir=tmp_path,
        prior_review=predictions["prior_review"],
    )
    assert "idata" not in fit
    model.sample.assert_not_called()
    model.save_model.assert_not_called()
    assert not (tmp_path / "posterior.nc").exists()
    assert not (tmp_path / "report.md").exists()


@pytest.mark.parametrize("button, flag", [(True, None), (False, "1")])
def test_sampling_requires_its_own_explicit_activation(
    notebook, tmp_path, button, flag
):
    model = SimpleNamespace(sample=_forbidden("authorized sampler entry"))
    with pytest.raises(AssertionError, match="authorized sampler entry"):
        notebook.fit_ddm.run(
            RANDOM_SEED=1,
            mo=mo,
            model=model,
            os=SimpleNamespace(
                environ={} if flag is None else {"BAYGENT_RUN_HSSM": flag}
            ),
            output_dir=tmp_path,
            prior_review=SimpleNamespace(value=button),
        )
    model.sample.assert_called_once()
    assert model.sample.call_args.kwargs["draws"] == 1000
    assert model.sample.call_args.kwargs["chains"] == 4
    assert model.sample.call_args.kwargs["sampler"] == "nutpie"
    assert not (tmp_path / "posterior.nc").exists()


def test_native_quantile_plot_saves_actual_replicate_points(
    notebook, observed, predictive, tmp_path
):
    """Exercise notebook kwargs against HSSM's native plot, using literal draws."""
    hssm = pytest.importorskip("hssm")
    from matplotlib.collections import PathCollection

    data = observed.assign(condition="teaching")
    predictive = predictive.copy(deep=True)
    # Native HSSM plotting joins covariates by positional observation index;
    # use the same zero-based observation labels as the notebook's saved fit.
    predictive["posterior_predictive"] = (
        predictive["posterior_predictive"]
        .to_dataset()
        .assign_coords(__obs__=np.arange(len(data)))
    )
    before = predictive.copy(deep=True)
    # Plotting needs these public model attributes only; a populated predictive
    # group must never cause HSSM to call either simulator or sampler.
    model = SimpleNamespace(
        data=data,
        response_str=RESPONSE,
        n_choices=2,
        sample_posterior_predictive=_forbidden("plot-triggered sampling"),
    )
    prior_figure, _ = plt.subplots()
    output, definitions = notebook.plot_posterior_evidence.run(
        data=data,
        hssm=hssm,
        mo=mo,
        model=model,
        output_dir=tmp_path,
        plt=plt,
        posterior=predictive,
        posterior_checks=pd.DataFrame(),
        prior_figure=prior_figure,
    )
    assert "Inspect joint predictions" in output.text
    assert output.text.count("image/png") == 2

    figure = definitions["quantile_figure"]
    assert definitions["figures_written"] is True
    assert figure.axes[0].lines  # Observed quantile lines share the saved figure.
    points = np.concatenate(
        [
            collection.get_offsets()
            for collection in figure.axes[0].collections
            if isinstance(collection, PathCollection)
        ]
    )
    # HSSM's QP defaults already separate choices within each chain/draw.
    # Two absent-choice replicates produce no conditional quantiles. Inserting
    # quantile_by="response" or explicit ax into the notebook's native call
    # broke this test under HSSM 0.5 before any of these points can be plotted.
    expected = [
        (0.5, 1.2),
        (0.5, 2.0),
        (0.5, 2.8),
        (0.5, 2.2),
        (0.5, 3.0),
        (0.5, 3.8),
        (0.75, 6.4),
        (0.75, 8.0),
        (0.75, 9.6),
        (0.25, 20.0),
        (0.25, 20.0),
        (0.25, 20.0),
        (1.0, 2.6),
        (1.0, 5.0),
        (1.0, 7.4),
        (1.0, 13.0),
        (1.0, 25.0),
        (1.0, 37.0),
    ]
    np.testing.assert_allclose(sorted(map(tuple, points)), sorted(expected))
    assert (tmp_path / "quantile_probability.png").stat().st_size > 0
    model.sample_posterior_predictive.assert_not_called()
    xr.testing.assert_identical(predictive, before)


def test_intervals_follow_arviz_defaults():
    """Intervals follow ArviZ's defaults (89% ETI) in all text and code."""
    import re

    example = Path(__file__).resolve().parents[2] / "examples" / "hssm-workflow"
    for name in ("analytical_ddm.py", "hssm_example_support.py", "README.md"):
        text = (example / name).read_text()
        assert not re.search(r"\b0\.94\b|94\s?%|_94\b|0\.03, 0\.97|hdi_prob", text), (
            name
        )
    notebook = (example / "analytical_ddm.py").read_text()
    assert "[0.055, 0.945]" in notebook and "hdi=[0.5, 0.89]" in notebook


def test_log_prior_uses_the_current_pymc_namespace():
    # pm.compute_log_prior warns on PyMC 6 and goes away in 2027; pm.stats is current.
    example = Path(__file__).resolve().parents[2]
    for path in (
        example / "examples/hssm-workflow/analytical_ddm.py",
        example / "hssm-workflow/references/priors-and-links.md",
    ):
        text = path.read_text()
        assert (
            "pm.stats.compute_log_prior(" in text
            and "pm.compute_log_prior(" not in text
        ), path.name
