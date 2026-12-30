"""Reproducibility check: compare every numeric value in the JSON/CSV results of two runs.

usage: python checks/compare_runs.py <old_dir> <new_dir>
Keys/columns present in only one run are listed but not counted as mismatches.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def flatten(obj, prefix=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from flatten(v, f"{prefix}/{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from flatten(v, f"{prefix}[{i}]")
    else:
        yield prefix, obj


old, new = Path(sys.argv[1]), Path(sys.argv[2])
n_cmp, mism, only = 0, [], []
for f in sorted(old.rglob("*")):
    if f.suffix not in {".json", ".csv"}:
        continue
    g = new / f.relative_to(old)
    if not g.exists():
        only.append(f"missing in new: {f.relative_to(old)}")
        continue
    if f.suffix == ".json":
        a, b = dict(flatten(json.load(open(f)))), dict(flatten(json.load(open(g))))
        # plot paths embed the run directory; ignore them
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                only.append(f"{f.name}{k} only in {'new' if k in b else 'old'}")
                continue
            n_cmp += 1
            x, y = a[k], b[k]
            if isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(x, bool):
                if not (np.isclose(x, y, rtol=1e-9, atol=1e-12) or (np.isnan(x) and np.isnan(y))):
                    mism.append(f"{f.name}{k}: {x} -> {y}")
            elif x != y:
                mism.append(f"{f.name}{k}: {x!r} -> {y!r}")
    else:
        a, b = pd.read_csv(f), pd.read_csv(g)
        common = [c for c in a.columns if c in b.columns]
        only += [f"{f.name}:{c} only in old" for c in a.columns if c not in b.columns]
        only += [f"{f.name}:{c} only in new" for c in b.columns if c not in a.columns]
        if len(a) != len(b):
            mism.append(f"{f.name}: {len(a)} rows -> {len(b)} rows")
            continue
        for c in common:
            n_cmp += len(a)
            if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c]):
                bad = ~np.isclose(a[c], b[c], rtol=1e-9, atol=1e-12, equal_nan=True)
            else:
                bad = a[c].astype(str).to_numpy() != b[c].astype(str).to_numpy()
            if bad.any():
                mism.append(f"{f.name}:{c}: {int(bad.sum())} rows differ")

print(f"compared {n_cmp} values across files in {old} vs {new}")
print(f"mismatches: {len(mism)}")
for m in mism:
    print("  MISMATCH", m)
print(f"keys/columns present in only one run (new outputs added since run 1): {len(only)}")
for o in only:
    print("  ", o)
