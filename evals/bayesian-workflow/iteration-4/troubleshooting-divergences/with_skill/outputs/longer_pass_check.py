"""The hardest case for the diagnostics (SYNTHETIC data, centered model).

In the "sample longer" rung (ladder_rungs.py), seeds 1887 and 1891 had
R-hat <= 1.01 and tau ESS >= 400 while P(tau<1) was ~3x too small. Re-run them,
save, and put them through the skill's own harness plus the per-chain triage,
to see which diagnostic (if any) still flags them.
"""

import json
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pymc as pm

from demo_model import centered_model
from triage import divergence_tail_share, per_chain_table

warnings.filterwarnings("ignore")
OUT = Path(__file__).parent
RES = OUT / "results"
SKILL_SCRIPTS = Path(sys.argv[1]) if len(sys.argv) > 1 else None
exact = json.load(open(RES / "exact_reference.json"))["exact_p_tau_lt_1"]

model = centered_model()
summary = {}
for seed in (1887, 1891):
    with model:
        idata = pm.sample(nuts_sampler="nutpie", nuts_sampler_kwargs={"low_rank_modified_mass_matrix": True},
                          chains=4, draws=4000, tune=3000, random_seed=seed, progressbar=False)
    nc = RES / f"longer_seed{seed}_inference_data.nc"
    idata.to_netcdf(nc)
    tau = idata["posterior"]["tau"].values.ravel()
    tab = per_chain_table(idata, ["mu", "tau"])
    share = divergence_tail_share(idata, ["tau"])["tau"]
    rec = {"p_tau_lt_1": float((tau < 1).mean()), "exact": exact,
           "n_divergent": int(idata["sample_stats"]["diverging"].sum()),
           "ebfmi_per_chain": tab["ebfmi"].round(3).tolist(),
           "div_per_chain": tab["n_divergent"].tolist(),
           "tau_tail_share": share}
    if SKILL_SCRIPTS:
        diag = RES / f"longer_seed{seed}_diagnostics.json"
        subprocess.run([sys.executable, str(SKILL_SCRIPTS / "diagnose_model.py"), "--idata", str(nc),
                        "--output", str(diag)], check=True, capture_output=True)
        chk = subprocess.run([sys.executable, str(SKILL_SCRIPTS / "check_diagnostics.py"), "--diagnostics",
                              str(diag), "--output", str(RES / f"longer_seed{seed}_check_report.json")],
                             check=True, capture_output=True, text=True)
        d = json.load(open(diag))["convergence"]
        rec["harness"] = {"rhat_ok": d["rhat"]["ok"], "rhat_max": d["rhat"]["max"],
                          "ess_bulk_min": d["ess_bulk"]["min"], "ess_tail_min": d["ess_tail"]["min"],
                          "ess_ok": d["ess_bulk"]["ok"] and d["ess_tail"]["ok"],
                          "divergences": d["divergences"], "bfmi": d["bfmi"],
                          "verdict": chk.stdout.splitlines()[1].strip()}
    summary[seed] = rec
    print(seed, json.dumps(rec, indent=1, default=float))
json.dump(summary, open(RES / "longer_pass_check.json", "w"), indent=2, default=float)
