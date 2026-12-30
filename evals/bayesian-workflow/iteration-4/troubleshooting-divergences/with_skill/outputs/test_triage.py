"""Tests for triage.py (written before the implementation).

Synthetic DataTrees with *known* injected structure, so each assertion checks
that the helper recovers what we planted.
"""

import arviz as az
import numpy as np
import pytest

from triage import divergence_location, per_chain_table

RNG = np.random.default_rng(sum(map(ord, "triage-tests")))
N_CHAINS, N_DRAWS = 4, 1000


def _ar1(n, phi, rng):
    """AR(1) series with unit marginal variance; phi near 1 mimics a stuck chain."""
    x = np.empty(n)
    x[0] = rng.normal()
    innov_sd = np.sqrt(1 - phi**2)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + rng.normal(scale=innov_sd)
    return x


def _make_dt(diverging, tau, extra=None, extra_stats=None):
    post = {"tau": tau}
    if extra:
        post.update(extra)
    energy = RNG.normal(size=(N_CHAINS, N_DRAWS))
    sample_stats = {
        "diverging": diverging,
        "energy": energy,
        "step_size": np.tile(np.array([0.4, 0.1, 0.4, 0.4])[:, None], (1, N_DRAWS)),
        "depth": np.full((N_CHAINS, N_DRAWS), 3),
        "maxdepth_reached": np.zeros((N_CHAINS, N_DRAWS), bool),
    }
    if extra_stats:
        sample_stats.update(extra_stats)
    return az.from_dict({"posterior": post, "sample_stats": sample_stats})


def test_per_chain_divergence_counts_and_pct():
    div = np.zeros((N_CHAINS, N_DRAWS), bool)
    div[1, :30] = True  # 30 in chain 1
    div[3, :5] = True  # 5 in chain 3
    dt = _make_dt(div, RNG.normal(size=(N_CHAINS, N_DRAWS)))
    tab = per_chain_table(dt, var_names=["tau"])
    assert tab["n_divergent"].tolist() == [0, 30, 0, 5]
    assert tab.loc[1, "pct_divergent"] == pytest.approx(3.0)
    assert tab["step_size"].tolist() == pytest.approx([0.4, 0.1, 0.4, 0.4])


def test_per_chain_ess_flags_the_stuck_chain():
    tau = RNG.normal(size=(N_CHAINS, N_DRAWS))
    tau[2] = _ar1(N_DRAWS, 0.995, RNG)  # chain 2 barely moves
    dt = _make_dt(np.zeros((N_CHAINS, N_DRAWS), bool), tau)
    tab = per_chain_table(dt, var_names=["tau"])
    ess = tab["ess_bulk[tau]"]
    assert int(ess.idxmin()) == 2
    assert ess[2] < 0.1 * ess.drop(2).min()
    assert "mean[tau]" in tab.columns


def test_per_chain_handles_vector_params_by_taking_worst_element():
    theta = RNG.normal(size=(N_CHAINS, N_DRAWS, 3))
    theta[0, :, 1] = _ar1(N_DRAWS, 0.995, RNG)
    dt = _make_dt(
        np.zeros((N_CHAINS, N_DRAWS), bool),
        RNG.normal(size=(N_CHAINS, N_DRAWS)),
        extra={"theta": theta},
    )
    tab = per_chain_table(dt, var_names=["theta"])
    assert int(tab["ess_bulk[theta]"].idxmin()) == 0


def test_divergence_location_low_tail_vs_scattered():
    tau = RNG.normal(size=(N_CHAINS, N_DRAWS))
    flat = tau.ravel()
    # Divergences planted at the 40 smallest tau values -> concentrated in low tail
    low_idx = np.argsort(flat)[:40]
    div_low = np.zeros(flat.size, bool)
    div_low[low_idx] = True
    loc_low = divergence_location(_make_dt(div_low.reshape(tau.shape), tau), ["tau"])
    assert loc_low["tau"] < 0.05

    # Divergences planted at random draws -> mean percentile near 0.5
    rand_idx = RNG.choice(flat.size, size=400, replace=False)
    div_rand = np.zeros(flat.size, bool)
    div_rand[rand_idx] = True
    loc_rand = divergence_location(_make_dt(div_rand.reshape(tau.shape), tau), ["tau"])
    assert 0.4 < loc_rand["tau"] < 0.6


def test_divergence_location_no_divergences_returns_nan():
    tau = RNG.normal(size=(N_CHAINS, N_DRAWS))
    loc = divergence_location(_make_dt(np.zeros_like(tau, bool), tau), ["tau"])
    assert np.isnan(loc["tau"])


def test_frozen_chain_is_flagged_not_reported_as_high_ess():
    """A chain that never moves must not look like the best-mixing chain.

    (Found in the demo: ESS of a constant series came back as n_draws.)
    """
    tau = RNG.normal(size=(N_CHAINS, N_DRAWS))
    tau[2] = 0.707  # frozen chain
    dt = _make_dt(np.zeros((N_CHAINS, N_DRAWS), bool), tau)
    tab = per_chain_table(dt, var_names=["tau"])
    assert np.isnan(tab.loc[2, "ess_bulk[tau]"])
    assert tab.loc[2, "pct_repeated"] == pytest.approx(100.0 * (N_DRAWS - 1) / (N_DRAWS - 1))
    assert tab.loc[0, "pct_repeated"] == pytest.approx(0.0)


def test_pct_repeated_counts_partial_sticking():
    tau = RNG.normal(size=(N_CHAINS, N_DRAWS))
    tau[1, 100:300] = tau[1, 100]  # stuck for 200 draws -> 199 repeats
    dt = _make_dt(np.zeros((N_CHAINS, N_DRAWS), bool), tau)
    tab = per_chain_table(dt, var_names=["tau"])
    assert tab.loc[1, "pct_repeated"] == pytest.approx(100.0 * 199 / (N_DRAWS - 1))


# --- added after adversarial review -------------------------------------------
from triage import divergence_tail_share  # noqa: E402


def _make_dt_logp(logp):
    return _make_dt(np.zeros((N_CHAINS, N_DRAWS), bool), RNG.normal(size=(N_CHAINS, N_DRAWS)),
                    extra_stats={"logp": logp})


def test_per_chain_mean_logp():
    logp = RNG.normal(-50, 1, size=(N_CHAINS, N_DRAWS))
    logp[2] = -43.0  # frozen chain in a high-density neck
    tab = per_chain_table(_make_dt_logp(logp), var_names=["tau"])
    assert tab.loc[2, "mean_logp"] == pytest.approx(-43.0)
    assert tab.loc[0, "mean_logp"] == pytest.approx(-50, abs=0.2)


def test_divergence_location_uses_midranks_for_ties():
    tau = RNG.normal(size=(N_CHAINS, N_DRAWS))
    tau[2] = np.quantile(tau[[0, 1, 3]], 0.14)  # frozen chain, 1000 tied values
    div = np.zeros((N_CHAINS, N_DRAWS), bool)
    div[2, :37] = True  # only the first 37 tied draws diverge
    loc = divergence_location(_make_dt(div, tau), ["tau"])
    # with midranks every tied draw gets the same percentile, regardless of which diverged
    flat = tau.ravel()
    expected = ((flat < tau[2, 0]).sum() + (1000 + 1) / 2 - 0.5) / flat.size
    assert loc["tau"] == pytest.approx(expected, abs=1e-12)


def test_tail_share_detects_low_tail_cluster_mean_misses():
    """Divergences at both the bottom and the middle: mean percentile looks unremarkable,
    tail share does not."""
    tau = RNG.normal(size=(N_CHAINS, N_DRAWS))
    flat = tau.ravel()
    order = np.argsort(flat)
    div = np.zeros(flat.size, bool)
    div[order[:6]] = True  # 6 in the extreme low tail
    div[order[flat.size // 2 - 1: flat.size // 2 + 2]] = True  # 3 in the middle
    dt = _make_dt(div.reshape(tau.shape), tau)
    share = divergence_tail_share(dt, ["tau"], q=0.10)["tau"]
    assert share["n_divergent"] == 9
    assert share["low"] == pytest.approx(6 / 9)
    assert share["high"] == pytest.approx(0.0)
    assert share["expected_if_scattered"] == pytest.approx(0.10)
    # binomial tail p-value for >= 6 of 9 in a 10% tail is tiny
    assert share["p_low"] < 1e-3


def test_tail_share_random_divergences_near_null():
    tau = RNG.normal(size=(N_CHAINS, N_DRAWS))
    div = np.zeros(tau.size, bool)
    div[RNG.choice(tau.size, size=400, replace=False)] = True
    share = divergence_tail_share(_make_dt(div.reshape(tau.shape), tau), ["tau"])["tau"]
    assert 0.05 < share["low"] < 0.15 and 0.05 < share["high"] < 0.15
    assert share["p_low"] > 0.01 and share["p_high"] > 0.01


def test_tail_share_counts_distinct_divergent_draws():
    tau = RNG.normal(size=(N_CHAINS, N_DRAWS))
    tau[2] = 0.0
    div = np.zeros((N_CHAINS, N_DRAWS), bool)
    div[2, :37] = True  # 37 divergences, all at one frozen point
    share = divergence_tail_share(_make_dt(div, tau), ["tau"])["tau"]
    assert share["n_divergent"] == 37
    assert share["n_distinct"] == 1
