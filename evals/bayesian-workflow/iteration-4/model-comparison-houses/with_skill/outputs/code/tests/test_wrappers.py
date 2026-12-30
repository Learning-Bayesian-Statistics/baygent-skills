"""Parity test for HousePriceWrapper.log_likelihood__i (the refit scorer used by
azs.reloo and azs.loo_kfold): seen vs unseen neighborhood routing, and that the
(chain, draw, obs) layout matches the posterior's own chain/draw order."""

import os
import sys

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from wrappers import HousePriceWrapper  # noqa: E402


def _df():
    return pd.DataFrame({
        "neighborhood": ["A", "A", "B", "B", "C"],
        "sqft": [1500, 2100, 1800, 2600, 1200],
        "bedrooms": [2, 3, 3, 4, 2],
        "price": [350_000.0, 480_000.0, 420_000.0, 610_000.0, 300_000.0],
    })


def _fake_posterior(n_chain=3, n_draw=4, nbhds=("A", "B", "C"), seed=0):
    rng = np.random.default_rng(seed)
    cd = ("chain", "draw")
    coords = {"chain": np.arange(n_chain), "draw": np.arange(n_draw), "neighborhood": list(nbhds)}
    post = xr.Dataset(
        {
            "intercept": (cd, 12.9 + rng.normal(0, 0.05, (n_chain, n_draw))),
            "beta_sqft": (cd, 0.2 + rng.normal(0, 0.02, (n_chain, n_draw))),
            "beta_bed": (cd, 0.01 + rng.normal(0, 0.01, (n_chain, n_draw))),
            "sigma": (cd, rng.uniform(0.12, 0.2, (n_chain, n_draw))),
            "sigma_nbhd": (cd, rng.uniform(0.15, 0.3, (n_chain, n_draw))),
            "nbhd_effect": (cd + ("neighborhood",), rng.normal(0, 0.2, (n_chain, n_draw, len(nbhds)))),
        },
        coords=coords,
    )
    return xr.DataTree.from_dict({"posterior": post})


def test_log_likelihood_i_routes_and_preserves_chain_draw_order():
    df = _df()
    w = HousePriceWrapper("hierarchical", df, idata_orig=None, seed=1)
    # hold out one house from seen nbhd "A" (A still has another house) and nbhd "C" entirely
    train, test = w.sel_observations([0, 4])
    assert set(train["neighborhood"]) == {"A", "B"}
    dt = _fake_posterior()
    dt.attrs["train_nbhds"] = sorted(set(train["neighborhood"]))
    ll = w.log_likelihood__i(test, dt)
    assert ll.dims == ("chain", "draw", "obs")
    assert list(ll.coords["obs"].values) == [0, 4]

    p = dt["posterior"]
    for c in range(3):
        for d in range(4):
            g = lambda v: float(p[v].isel(chain=c, draw=d))  # noqa: E731
            for j, row in enumerate(test.itertuples()):
                mu = (g("intercept") + g("beta_sqft") * w.std(test.iloc[[j]], "sqft")[0]
                      + g("beta_bed") * w.std(test.iloc[[j]], "bedrooms")[0])
                y = np.log(row.price)
                if row.neighborhood == "A":  # seen: use the fitted effect
                    eff = float(p["nbhd_effect"].isel(chain=c, draw=d).sel(neighborhood="A"))
                    expected = stats.norm.logpdf(y, mu + eff, g("sigma"))
                else:  # unseen: marginal over a new effect
                    expected = stats.norm.logpdf(y, mu, np.hypot(g("sigma"), g("sigma_nbhd")))
                np.testing.assert_allclose(float(ll.isel(chain=c, draw=d, obs=j)), expected, rtol=1e-12)


def test_log_likelihood_i_pooled_ignores_neighborhoods():
    df = _df()
    w = HousePriceWrapper("pooled", df, idata_orig=None, seed=1)
    _, test = w.sel_observations(2)  # scalar index, as azs.reloo passes it
    dt = _fake_posterior()
    ll = w.log_likelihood__i(test, dt)
    p = dt["posterior"]
    mu = (p["intercept"] + p["beta_sqft"] * w.std(test, "sqft")[0] + p["beta_bed"] * w.std(test, "bedrooms")[0])
    expected = stats.norm.logpdf(np.log(test["price"].iloc[0]), mu.values, p["sigma"].values)
    np.testing.assert_allclose(ll.isel(obs=0).values, expected, rtol=1e-12)
