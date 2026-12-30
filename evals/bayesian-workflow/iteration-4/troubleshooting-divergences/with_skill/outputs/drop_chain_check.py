"""What if you just drop the stuck chain? (SYNTHETIC demo fit, seed chosen in demo_divergences.py)"""
import json
import warnings
from pathlib import Path

import arviz as az
import arviz_stats as azs

warnings.filterwarnings("ignore")
RES = Path(__file__).parent / "results"
dt = az.from_netcdf(RES / "centered_frozen_inference_data.nc")
exact = json.load(open(RES / "exact_reference.json"))["exact_p_tau_lt_1"]
kept = dt.sel(chain=[0, 1, 3])  # drop frozen chain 2
out = {}
for label, d in [("all 4 chains", dt), ("stuck chain dropped", kept)]:
    s = azs.summary(d, var_names=["mu", "tau"])
    tau = d["posterior"]["tau"].values.ravel()
    out[label] = {"rhat_tau": float(s.loc["tau", "r_hat"]), "rhat_mu": float(s.loc["mu", "r_hat"]),
                  "ess_bulk_tau": float(s.loc["tau", "ess_bulk"]), "p_tau_lt_1": float((tau < 1).mean())}
    print(f"{label:22s} R-hat tau={out[label]['rhat_tau']:.3f} mu={out[label]['rhat_mu']:.3f} "
          f"ESS_bulk tau={out[label]['ess_bulk_tau']:.0f}  P(tau<1)={out[label]['p_tau_lt_1']:.3f} (exact {exact:.3f})")
json.dump(out, open(RES / "drop_chain_check.json", "w"), indent=2)
