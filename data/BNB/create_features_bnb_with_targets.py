"""
Create Phase-6E Multi Targets for BNB
-------------------------------------
Adds:
 - future returns (6h, 12h, 24h)
 - binary direction targets (1 if return > 0 else 0)
Saves output:
 datasets/processed/BNBUSDT/BNBUSDT_phase6E_multi_targets.parquet
"""

import pandas as pd
from pathlib import Path
import numpy as np

# ------------------------------------------------------------
# CONFIG
# ------------------------------------------------------------
SYMBOL = "BNBUSDT"
SRC = Path(f"datasets/processed/{SYMBOL}/processed_phase4/{SYMBOL}_phase4.parquet")
DEST = Path(f"datasets/processed/{SYMBOL}/processed_phase6E_multi/{SYMBOL}_phase6E_multi_targets.parquet")

# ------------------------------------------------------------
# LOAD DATA
# ------------------------------------------------------------
print(f"📦 Loading {SRC} ...")
df = pd.read_parquet(SRC)

# Use the 1h close price
if "1h_close" not in df.columns:
    raise KeyError("❌ Missing '1h_close' column for return calculation.")
close = df["1h_close"]

# ------------------------------------------------------------
# CREATE TARGETS
# ------------------------------------------------------------
for horizon in [6, 12, 24]:
    df[f"future_return_{horizon}h"] = close.shift(-horizon) / close - 1
    df[f"direction_{horizon}h"] = (df[f"future_return_{horizon}h"] > 0).astype(int)

# Drop last rows with NaN targets
df = df.dropna(subset=[f"future_return_{h}h" for h in [6, 12, 24]])

# ------------------------------------------------------------
# SAVE RESULT
# ------------------------------------------------------------
DEST.parent.mkdir(parents=True, exist_ok=True)
df.to_parquet(DEST, index=False)
print(f"✅ Saved to {DEST}")
