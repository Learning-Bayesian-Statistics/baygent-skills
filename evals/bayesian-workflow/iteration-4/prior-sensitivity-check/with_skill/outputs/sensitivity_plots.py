"""Figures comparing the program effect across prior scenarios (reads refits/*.nc).

Scenarios are stacked along a labelled ``scenario`` dimension so ArviZ labels each row.
"""

import os

import arviz_plots as azp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import xarray as xr

RESULTS = "safety-program"
REFITS = os.path.join(RESULTS, "refits")
ALL = [
    "informative",
    "informative_studentt",
    "informative_discounted",
    "weakly_informative",
    "skeptical",
    "informative_no_trend",
    "weakly_informative_no_trend",
]
TREND = ALL[:5]


def stack(names, group, var):
    return xr.concat(
        [xr.open_datatree(os.path.join(REFITS, f"{n}.nc"))[group].to_dataset()[[var]] for n in names],
        dim="scenario",
    ).assign_coords(scenario=names)


# (a) forest: posterior rate ratio under every scenario (89% ETI thin, 50% thick)
dt = xr.DataTree.from_dict({"posterior": stack(ALL, "posterior", "rate_ratio")})
pc = azp.plot_forest(dt, var_names=["rate_ratio"], combined=True, figure_kwargs={"figsize": (9, 4.5)})
fig = plt.gcf()
for ax in fig.axes:
    if ax.get_xlim()[0] > 0.3:  # the interval panel
        ax.axvline(0.85, color="grey", ls="--", lw=1)
        ax.axvline(1.0, color="black", lw=0.8)
fig.suptitle("Posterior rate ratio by prior scenario (dashed: simulated truth 0.85)", fontsize=10)
pc.savefig(os.path.join(RESULTS, "sensitivity_forest.png"))
plt.close("all")

# (b) prior vs posterior for the 5 effect priors (trend model), on the log-RR scale
dt_pp = xr.DataTree.from_dict(
    {"posterior": stack(TREND, "posterior", "log_rr"), "prior": stack(TREND, "prior", "log_rr")}
)
pc = azp.plot_prior_posterior(dt_pp, var_names=["log_rr"], col_wrap=3, figure_kwargs={"figsize": (12, 6)})
fig = plt.gcf()
for ax in fig.axes:
    if not ax.lines:  # empty facet / legend axes
        ax.set_visible(ax.has_data())
        continue
    ax.set_xlim(-0.8, 0.4)
    ax.axvline(0.0, color="black", lw=0.8)
fig.suptitle("Prior (blue) vs posterior (orange) of log rate ratio; 0 = no effect, log(0.75) = -0.29", fontsize=10)
pc.savefig(os.path.join(RESULTS, "sensitivity_prior_posterior.png"))
