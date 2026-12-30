"""ArviZ SamplingWrapper that refits the house-price models — used by both
``azs.reloo`` (exact LOO for high-Pareto-k houses) and ``azs.loo_kfold``
(leave-neighborhood-out cross-validation)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pymc as pm
import xarray as xr
import arviz_stats as azs
from arviz_stats import SamplingWrapper

from cv_utils import heldout_loglik
from models import BUILDERS, Standardizer


def _flat(da):
    return np.asarray(da.stack(sample=("chain", "draw")).transpose("sample", ...).values)


class HousePriceWrapper(SamplingWrapper):
    def __init__(self, name, df: pd.DataFrame, idata_orig, seed: int,
                 draws: int = 1000, tune: int = 1000, chains: int = 4,
                 target_accept: float | None = None):
        super().__init__(model=None, idata_orig=idata_orig)
        self.name = name
        self.df = df.reset_index(drop=True)
        self.std = Standardizer(self.df)  # fixed on full X (no y): same meaning in every refit
        self.nbhds = sorted(self.df["neighborhood"].unique())
        self.rng = np.random.default_rng(seed)
        self.draws, self.tune, self.chains = draws, tune, chains
        self.target_accept = target_accept
        self.fit_log = []  # convergence of every refit: never trust CV from a broken refit

    def sel_observations(self, idx):
        idx = np.atleast_1d(np.asarray(idx, dtype=int))
        mask = np.ones(len(self.df), dtype=bool)
        mask[idx] = False
        train = self.df[mask].reset_index(drop=True)
        test = self.df.iloc[idx].copy()
        test["_index"] = idx
        return train, test

    def sample(self, train):
        with BUILDERS[self.name](train, self.std, self.nbhds):
            idata = pm.sample(
                draws=self.draws, tune=self.tune, chains=self.chains,
                nuts_sampler="nutpie",
                nuts_sampler_kwargs={"low_rank_modified_mass_matrix": True},
                random_seed=self.rng, progressbar=False,
                **({"target_accept": self.target_accept} if self.target_accept else {}),
            )
        rhat = azs.rhat(idata["posterior"].to_dataset())
        ess = azs.ess(idata["posterior"].to_dataset(), method="tail")
        self.fit_log.append({
            "n_train": len(train),
            "train_neighborhoods": int(train["neighborhood"].nunique()),
            "rhat_max": float(max(float(rhat[v].max()) for v in rhat.data_vars)),
            "ess_tail_min": float(min(float(ess[v].min()) for v in ess.data_vars)),
            "divergences": int(idata["sample_stats"]["diverging"].sum()),
        })
        return {"idata": idata, "train_nbhds": set(train["neighborhood"])}

    def get_inference_data(self, fitted):
        fitted["idata"].attrs["train_nbhds"] = sorted(fitted["train_nbhds"])
        return fitted["idata"]

    def log_likelihood__i(self, excluded_obs, idata__i):
        test = excluded_obs
        p = idata__i["posterior"]
        y = np.log(test["price"].to_numpy())
        mu = (
            _flat(p["intercept"])[:, None]
            + _flat(p["beta_sqft"])[:, None] * self.std(test, "sqft")[None, :]
            + _flat(p["beta_bed"])[:, None] * self.std(test, "bedrooms")[None, :]
        )
        sigma = _flat(p["sigma"])
        if self.name == "pooled":
            ll = heldout_loglik(y, mu, sigma)
        else:
            train_nbhds = set(idata__i.attrs["train_nbhds"])
            seen = test["neighborhood"].isin(train_nbhds).to_numpy()
            effect = _flat(p["nbhd_effect"].sel(neighborhood=xr.DataArray(test["neighborhood"].to_numpy(), dims="obs")))
            ll = heldout_loglik(y, mu, sigma, tau=_flat(p["sigma_nbhd"]), effect=effect, seen=seen)
        n_chain, n_draw = p.sizes["chain"], p.sizes["draw"]
        return xr.DataArray(
            ll.reshape(n_chain, n_draw, -1),
            dims=("chain", "draw", "obs"),
            coords={"obs": test["_index"].to_numpy()},
        )
