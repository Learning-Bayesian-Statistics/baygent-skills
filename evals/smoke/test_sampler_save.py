"""The skill's sampling step must be able to save its results.

SKILL.md samples with nutpie and saves immediately with ``idata.to_netcdf``.
Some nutpie releases attach a dict attribute that netCDF cannot store on the
PyMC 5 stack, so pin nutpie in the env files and keep this round trip green.
"""

import numpy as np
import pytest

pm = pytest.importorskip("pymc")
pytest.importorskip("nutpie")


def test_nutpie_fit_round_trips_through_netcdf(tmp_path):
    with pm.Model():
        a = pm.Normal("a")
        pm.Normal("y", a, 1, observed=np.random.default_rng(0).normal(size=20))
        idata = pm.sample(
            draws=50, tune=50, chains=2, nuts_sampler="nutpie", progressbar=False, random_seed=1
        )
    path = tmp_path / "fit.nc"
    idata.to_netcdf(str(path))
    assert path.stat().st_size > 0
