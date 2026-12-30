"""Per-chain triage for "divergences + R-hat > 1.01 + one chain looks stuck".

Complements the skill's diagnose_model.py (which reports pooled diagnostics)
by answering two questions it does not:

1. *Which* chain is misbehaving, and how (divergences, step size, tree depth,
   E-BFMI, per-chain ESS and mean)?            -> per_chain_table()
2. Are the divergences scattered (often benign) or concentrated in one tail of
   a parameter (e.g. the small-sigma neck of a funnel)?
   -> divergence_tail_share() (share of divergent draws in the bottom/top 10%,
      with a binomial reference) and divergence_location() (mean percentile;
      a coarse summary -- ~0.5 does NOT rule out clustering)

Works on nutpie and PyMC-NUTS output (the two name their sample stats differently).

Usage on your own fit:
    python triage.py --idata model_output.nc --var-names tau mu
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

import arviz_stats as azs
from scipy import stats as sps

# Sample-stat names differ by sampler: (nutpie, PyMC NUTS)
_STEP = ("step_size",)
_DEPTH = ("depth", "tree_depth")
_MAXDEPTH = ("maxdepth_reached", "reached_max_treedepth")
_LOGP = ("logp", "lp")


def _first(ds, names):
    for n in names:
        if n in ds.data_vars:
            return ds[n]
    return None


def _ebfmi(energy: np.ndarray) -> float:
    """E-BFMI for one chain, same formula as ArviZ's bfmi."""
    return float(np.square(np.diff(energy)).mean() / np.var(energy))


def _single_chain_ess(da) -> float:
    """Minimum bulk ESS over the elements of one chain's draws of one variable.

    NaN if any element never moves: ESS of a constant series is undefined, and
    ArviZ returns n_draws for it -- which would make a frozen chain look like
    the best-mixing one.
    """
    flat = np.asarray(da).reshape(da.sizes["draw"], -1)
    if np.any(np.ptp(flat, axis=0) == 0):
        return np.nan
    ess = azs.ess(da, sample_dims=["chain", "draw"], method="bulk")
    return float(np.nanmin(np.asarray(ess)))


def _pct_repeated(post_chain, var_names) -> float:
    """% of transitions where every listed variable equals its previous draw.

    NUTS repeats a draw now and then (~10% in healthy demo chains); ~100% means
    the chain is frozen, and long runs of repeats mean it is sticking.
    """
    same = None
    for v in var_names:
        x = np.asarray(post_chain[v]).reshape(post_chain.sizes["draw"], -1)
        eq = np.all(x[1:] == x[:-1], axis=1)
        same = eq if same is None else same & eq
    return 100.0 * float(same.mean())


def per_chain_table(dt, var_names) -> pd.DataFrame:
    """One row per chain: sampler behaviour plus per-chain ESS and mean of `var_names`."""
    post = dt["posterior"].ds if hasattr(dt["posterior"], "ds") else dt["posterior"]
    stats = dt["sample_stats"].ds if hasattr(dt["sample_stats"], "ds") else dt["sample_stats"]
    chains = post["chain"].values
    rows = []
    for c in chains:
        st = stats.sel(chain=c)
        div = st["diverging"].values.astype(bool)
        row = {
            "chain": int(c),
            "n_divergent": int(div.sum()),
            "pct_divergent": 100.0 * div.mean(),
        }
        step = _first(st, _STEP)
        row["step_size"] = float(step.mean()) if step is not None else np.nan
        depth = _first(st, _DEPTH)
        row["mean_tree_depth"] = float(depth.mean()) if depth is not None else np.nan
        maxd = _first(st, _MAXDEPTH)
        row["pct_max_depth"] = 100.0 * float(maxd.astype(bool).mean()) if maxd is not None else np.nan
        row["ebfmi"] = _ebfmi(st["energy"].values) if "energy" in st.data_vars else np.nan
        # Higher mean log-density than the others: stuck in a narrow high-density
        # region (e.g. a funnel neck). Lower: stuck in a worse local mode.
        logp = _first(st, _LOGP)
        row["mean_logp"] = float(logp.mean()) if logp is not None else np.nan
        row["pct_repeated"] = _pct_repeated(post.sel(chain=c), var_names)
        for v in var_names:
            da = post[v].sel(chain=[c])
            row[f"ess_bulk[{v}]"] = _single_chain_ess(da)
            if da.ndim == 2:  # scalar parameter: chain, draw
                row[f"mean[{v}]"] = float(da.mean())
        rows.append(row)
    return pd.DataFrame(rows).set_index("chain")


def divergence_location(dt, var_names) -> dict:
    """Mean pooled-posterior percentile of the divergent draws, per scalar element.

    Near 0 or 1: divergences concentrated in one tail -- the signature of a
    region the sampler cannot traverse (e.g. small-scale neck of a funnel).
    ~0.5 does NOT mean scattered: a middle cluster, clusters in both tails, or a
    small tail cluster diluted by a few other divergences all give mid values.
    Prefer divergence_tail_share() and the pair plot. NaN when no divergences.
    """
    post = dt["posterior"].ds if hasattr(dt["posterior"], "ds") else dt["posterior"]
    stats = dt["sample_stats"].ds if hasattr(dt["sample_stats"], "ds") else dt["sample_stats"]
    div = stats["diverging"].values.astype(bool).ravel()
    out = {}
    for v in var_names:
        da = post[v]
        arr = da.values.reshape(da.sizes["chain"] * da.sizes["draw"], -1)
        for j in range(arr.shape[1]):
            key = v if arr.shape[1] == 1 else f"{v}[{j}]"
            if not div.any():
                out[key] = np.nan
                continue
            out[key] = float(_pooled_percentiles(arr[:, j])[div].mean())
    return out


def _pooled_percentiles(x):
    """Mid-rank percentiles, so tied draws (a frozen chain) share one value."""
    return (sps.rankdata(x, method="average") - 0.5) / x.size


def divergence_tail_share(dt, var_names, q=0.10) -> dict:
    """Share of divergent draws in the bottom / top ``q`` of the pooled posterior.

    If divergences were scattered at random, each share would be about ``q``.
    ``p_low`` / ``p_high`` are binomial tail probabilities of seeing at least
    that many in the tail under that null. Divergences arrive in bursts (and a
    frozen chain repeats one point), so these p-values are optimistic: read them
    together with ``n_distinct`` (number of distinct divergent values) and the
    pair plot.
    """
    post = dt["posterior"].ds if hasattr(dt["posterior"], "ds") else dt["posterior"]
    stats = dt["sample_stats"].ds if hasattr(dt["sample_stats"], "ds") else dt["sample_stats"]
    div = stats["diverging"].values.astype(bool).ravel()
    n = int(div.sum())
    out = {}
    for v in var_names:
        da = post[v]
        arr = da.values.reshape(da.sizes["chain"] * da.sizes["draw"], -1)
        for j in range(arr.shape[1]):
            key = v if arr.shape[1] == 1 else f"{v}[{j}]"
            if n == 0:
                out[key] = {"n_divergent": 0, "n_distinct": 0, "low": np.nan, "high": np.nan,
                            "expected_if_scattered": q, "p_low": np.nan, "p_high": np.nan}
                continue
            pct = _pooled_percentiles(arr[:, j])[div]
            k_low, k_high = int((pct < q).sum()), int((pct > 1 - q).sum())
            out[key] = {
                "n_divergent": n,
                "n_distinct": int(np.unique(arr[div, j]).size),
                "low": k_low / n,
                "high": k_high / n,
                "expected_if_scattered": q,
                "p_low": float(sps.binom.sf(k_low - 1, n, q)),
                "p_high": float(sps.binom.sf(k_high - 1, n, q)),
            }
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--idata", required=True)
    p.add_argument("--var-names", nargs="+", required=True)
    args = p.parse_args()
    import arviz as az

    dt = az.from_netcdf(args.idata)
    with pd.option_context("display.width", 200, "display.max_columns", 50):
        print(per_chain_table(dt, args.var_names).round(3))
    print("\nShare of divergent draws in the bottom / top 10% of each parameter"
          " (about 0.10 each if scattered):")
    for k, d in divergence_tail_share(dt, args.var_names).items():
        print(f"  {k}: low={d['low']:.2f} (p={d['p_low']:.2g})  high={d['high']:.2f} "
              f"(p={d['p_high']:.2g})  n_divergent={d['n_divergent']}  n_distinct={d['n_distinct']}")


if __name__ == "__main__":
    main()
