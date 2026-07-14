#!/usr/bin/env python3
"""
compare_1h_phase7S_vs_phase6E.py
Load the summaries produced by evaluate_phase7S.py and evaluate_phase6E.py and build a head-to-head comparison for 1h direction.
Saves reports/compare_1h.csv
"""
import pandas as pd
from pathlib import Path
OUT = Path("reports")
OUT.mkdir(exist_ok=True, parents=True)

p7 = OUT / "phase7S_summary.csv"
p6 = OUT / "phase6E_summary.csv"

if not p7.exists() or not p6.exists():
    print("Missing summary files. Run evaluate_phase7S.py and evaluate_phase6E.py first.")
    print("Looking for:", p7, p6)
    raise SystemExit(1)

df7 = pd.read_csv(p7)
df6 = pd.read_csv(p6)

# Normalize coin name column
df7 = df7.rename(columns={c: c for c in df7.columns})
df6 = df6.rename(columns={c: c for c in df6.columns})

# get 1h accuracy from phase7S summary (it uses 'accuracy' column) and from phase6E summary '1h_acc'
if "accuracy" in df7.columns:
    df7_sub = df7[["coin","accuracy"]].copy()
    df7_sub = df7_sub.rename(columns={"accuracy":"phase7S_1h_acc"})
else:
    df7_sub = pd.DataFrame(columns=["coin","phase7S_1h_acc"])

if "1h_acc" in df6.columns:
    df6_sub = df6[["coin","1h_acc"]].copy().rename(columns={"1h_acc":"phase6E_1h_acc"})
else:
    # maybe different naming; try to find columns that match pattern
    col = next((c for c in df6.columns if c.endswith("_acc") and c.startswith("1h")), None)
    if col:
        df6_sub = df6[["coin", col]].rename(columns={col:"phase6E_1h_acc"})
    else:
        df6_sub = pd.DataFrame(columns=["coin","phase6E_1h_acc"])

# merge
cmp = pd.merge(df7_sub, df6_sub, on="coin", how="outer")
cmp["phase7S_1h_acc"] = pd.to_numeric(cmp["phase7S_1h_acc"], errors="coerce")
cmp["phase6E_1h_acc"] = pd.to_numeric(cmp["phase6E_1h_acc"], errors="coerce")
cmp["better"] = cmp.apply(lambda r: "phase7S" if r["phase7S_1h_acc"] > r["phase6E_1h_acc"] else ("phase6E" if r["phase6E_1h_acc"] > r["phase7S_1h_acc"] else "tie"), axis=1)

cmp.to_csv(OUT / "compare_1h.csv", index=False)
print("Saved comparison:", OUT / "compare_1h.csv")
print(cmp.to_string(index=False))
