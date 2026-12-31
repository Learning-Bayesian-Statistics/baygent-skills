"""Tests for the pure-logic pieces of the blood-pressure analysis (written first, TDD).

Run with:
    <env-python> -m pytest -q test_bp_lib.py
"""

import numpy as np
import pytest
from scipy import stats

import bp_lib


# --------------------------------------------------------------------------- data
def test_simulated_trial_shape_and_balance():
    df, truth = bp_lib.simulate_trial(seed=1)
    assert len(df) == 160
    assert (df["group"] == "drug").sum() == 80
    assert (df["group"] == "placebo").sum() == 80
    assert set(df.columns) >= {"patient_id", "group", "treated", "sbp_pre", "sbp_post"}
    # treated indicator is exactly the group label
    assert ((df["group"] == "drug").astype(int) == df["treated"]).all()
    assert df["patient_id"].is_unique


def test_simulated_trial_plausible_bp_values():
    df, _ = bp_lib.simulate_trial(seed=2)
    for col in ["sbp_pre", "sbp_post"]:
        assert df[col].between(90, 220).all(), col
    # enrolment criterion: hypertensive at baseline
    assert (df["sbp_pre"] >= 140).all()


def test_simulated_trial_is_reproducible():
    a, _ = bp_lib.simulate_trial(seed=3)
    b, _ = bp_lib.simulate_trial(seed=3)
    c, _ = bp_lib.simulate_trial(seed=4)
    assert a.equals(b)
    assert not a.equals(c)


def test_simulated_effect_sign_convention():
    """A negative true effect must show up as larger SBP drops in the drug arm."""
    df, truth = bp_lib.simulate_trial(seed=5, n_per_arm=5000)
    change = df["sbp_post"] - df["sbp_pre"]
    diff = change[df["treated"] == 1].mean() - change[df["treated"] == 0].mean()
    assert truth["treatment_effect"] < 0
    assert diff == pytest.approx(truth["treatment_effect"], abs=0.6)


# ---------------------------------------------------------------- prior elicitation
def test_normal_from_range_puts_requested_mass_in_range():
    mu, sigma = bp_lib.normal_from_range(-20, 5, mass=0.95)
    mass = stats.norm(mu, sigma).cdf(5) - stats.norm(mu, sigma).cdf(-20)
    assert mass == pytest.approx(0.95, abs=0.005)
    assert mu == pytest.approx(-7.5, abs=0.05)  # symmetric range -> centred


def test_gamma_from_range_puts_requested_mass_in_range():
    alpha, beta = bp_lib.gamma_from_range(4, 20, mass=0.95)
    dist = stats.gamma(a=alpha, scale=1 / beta)
    assert dist.cdf(20) - dist.cdf(4) == pytest.approx(0.95, abs=0.005)
    assert alpha > 1  # mode away from zero, as the skill recommends for scales


# ----------------------------------------------------------- posterior summaries
def test_prob_below_on_known_draws():
    draws = np.array([-12.0, -8.0, -6.0, -4.0, 1.0])
    assert bp_lib.prob_below(draws, 0) == pytest.approx(0.8)
    assert bp_lib.prob_below(draws, -5) == pytest.approx(0.6)


def test_eti_on_uniform_grid():
    draws = np.linspace(0, 100, 100_001)
    lo, hi = bp_lib.eti(draws, 0.89)
    assert lo == pytest.approx(5.5, abs=0.01)
    assert hi == pytest.approx(94.5, abs=0.01)


def test_natural_frequency_wording():
    assert bp_lib.natural_frequency(0.995) == "more than 99 in 100"
    assert bp_lib.natural_frequency(0.904) == "about 90 in 100"
    assert bp_lib.natural_frequency(0.004) == "fewer than 1 in 100"


# ------------------------------------------------------------------- model builder
PRIORS = {
    "intercept": (145, 12.8),
    "baseline_slope": (0.6, 0.26),
    "treatment_effect": (-7.5, 6.4),
    "sigma": (7.3, 0.635),
}


def test_build_ancova_free_variables():
    df, _ = bp_lib.simulate_trial(seed=6)
    m = bp_lib.build_ancova(df, PRIORS)
    names = {v.name for v in m.free_RVs}
    assert names == {"intercept", "baseline_slope", "treatment_effect", "sigma"}


def test_change_score_variant_fixes_slope():
    df, _ = bp_lib.simulate_trial(seed=6)
    m = bp_lib.build_ancova(df, PRIORS, baseline_slope_fixed=1.0)
    assert "baseline_slope" not in {v.name for v in m.free_RVs}


def test_sigma_by_arm_indexes_correct_arm():
    """sigma[0] must apply to placebo rows and sigma[1] to drug rows."""
    import pymc as pm

    df, _ = bp_lib.simulate_trial(seed=6)
    m = bp_lib.build_ancova(df, PRIORS, sigma_by_arm=True)
    point = {
        "intercept": 150.0,
        "baseline_slope": 0.7,
        "treatment_effect": -6.0,
        "sigma_log__": np.log([5.0, 20.0]),
    }
    # pointwise log-lik of a placebo row must match Normal(sd=5), a drug row Normal(sd=20)
    ll = m.compile_fn(m.logp(vars=m.observed_RVs, sum=False)[0], inputs=m.value_vars)(point)
    pre_c = df["sbp_pre"] - df["sbp_pre"].mean()
    mu = 150 + 0.7 * pre_c - 6.0 * df["treated"]
    sd = np.where(df["treated"] == 1, 20.0, 5.0)
    expected = stats.norm(mu, sd).logpdf(df["sbp_post"])
    np.testing.assert_allclose(ll, expected, rtol=1e-6)


# ------------------------------------------------------------------- data loading
def test_load_trial_accepts_simulated_data(tmp_path):
    df, _ = bp_lib.simulate_trial(seed=7)
    p = tmp_path / "trial.csv"
    df.to_csv(p, index=False)
    out = bp_lib.load_trial(str(p))
    assert len(out) == 160


@pytest.mark.parametrize(
    "corrupt, msg",
    [
        (lambda d: d.drop(columns="sbp_pre"), "missing columns"),
        (lambda d: d.assign(sbp_post=d["sbp_post"].where(d.index != 3)), "missing values"),
        (lambda d: d.assign(treated=d["treated"] * 2), "coded 0"),
        (lambda d: d.assign(group="drug"), "disagree"),
        (lambda d: d.assign(patient_id="P001"), "unique"),
    ],
)
def test_load_trial_rejects_bad_data(tmp_path, corrupt, msg):
    df, _ = bp_lib.simulate_trial(seed=7)
    p = tmp_path / "trial.csv"
    corrupt(df).to_csv(p, index=False)
    with pytest.raises(ValueError, match=msg):
        bp_lib.load_trial(str(p))


# ------------------------------------------------- expected share below a threshold
def _toy_posterior(sigma_by_arm=False):
    import xarray as xr

    def da(v):
        return xr.DataArray(np.asarray(v, float).reshape(1, -1), dims=("chain", "draw"))

    post = xr.Dataset(
        {
            "intercept": da([150.0, 152.0]),
            "baseline_slope": da([0.5, 0.7]),
            "treatment_effect": da([-6.0, -4.0]),
        }
    )
    if sigma_by_arm:
        post["sigma"] = xr.DataArray(
            np.array([[[10.0, 8.0], [12.0, 9.0]]]),
            dims=("chain", "draw", "arm"),
            coords={"arm": ["placebo", "drug"]},
        )
    else:
        post["sigma"] = da([10.0, 12.0])
    return post


def test_expected_share_below_matches_scipy():
    post = _toy_posterior()
    pre_c = np.array([-5.0, 0.0, 10.0])
    out = bp_lib.expected_share_below(post, pre_c, treated=1, threshold=140)
    # draw 0: mu = 150 + 0.5*pre_c - 6, sigma 10
    exp0 = stats.norm.cdf((140 - (150 + 0.5 * pre_c - 6.0)) / 10.0).mean()
    exp1 = stats.norm.cdf((140 - (152 + 0.7 * pre_c - 4.0)) / 12.0).mean()
    np.testing.assert_allclose(out.values.ravel(), [exp0, exp1])


def test_expected_share_below_uses_arm_sigma_and_fixed_slope():
    post = _toy_posterior(sigma_by_arm=True).drop_vars("baseline_slope")
    pre_c = np.array([-5.0, 0.0, 10.0])
    out = bp_lib.expected_share_below(post, pre_c, treated=0, baseline_slope_fixed=1.0)
    exp0 = stats.norm.cdf((140 - (150 + pre_c)) / 10.0).mean()  # placebo sigma, draw 0
    exp1 = stats.norm.cdf((140 - (152 + pre_c)) / 12.0).mean()  # placebo sigma, draw 1
    np.testing.assert_allclose(out.values.ravel(), [exp0, exp1])
