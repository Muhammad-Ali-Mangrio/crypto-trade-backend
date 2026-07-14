# data/create_features_btc_phase7_conf_fixed.py
"""
Phase-7 (Fixed): Create BTCUSDT features with confidence and normalization
Based on Phase-6E output but cleaned, normalized, and NaN-protected.
"""

from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import tensorflow as tf

SRC = Path("datasets/processed_phase6E/BTCUSDT_phase6E.parquet")
OUT = Path("datasets/processed_phase7_fixed/BTCUSDT_phase7_fixed.parquet")
OUT.parent.mkdir(parents=True, exist_ok=True)

print("📂 Loading dataset:", SRC)
df = pd.read_parquet(SRC)
print(f"✅ Loaded: {df.shape}")

# Drop duplicate columns if any
df = df.loc[:, ~df.columns.duplicated()]

# -------------------------------------------------------------------
# 1. Feature Engineering: Reuse conf_1h if exists, otherwise generate placeholder
# -------------------------------------------------------------------
if "conf_1h" not in df.columns:
    print("⚠️ conf_1h not found, creating dummy confidence...")
    df["conf_1h"] = np.random.uniform(0.4, 0.7, len(df))

# 2. Handle NaNs
df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna().reset_index(drop=True)
print(f"✅ Cleaned NaNs, final shape: {df.shape}")

# 3. Normalize all numeric columns
scaler = StandardScaler()
num_cols = df.select_dtypes(include=np.number).columns
df[num_cols] = scaler.fit_transform(df[num_cols])

# 4. Clamp targets (prevent extreme values)
for col in [c for c in df.columns if "target_" in c]:
    df[col] = df[col].clip(-5, 5)

# -------------------------------------------------------------------
# 5. Save
# -------------------------------------------------------------------
df.to_parquet(OUT)
print(f"✅ Saved normalized dataset → {OUT}")
