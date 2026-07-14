# data/create_targets_btc.py
from pathlib import Path
import pandas as pd
import numpy as np

# input: phase1 (multi-TF features)
PHASE1 = Path("datasets/processed/DOGEUSDT/processed_phase1/DOGEUSDT_phase1.parquet")
OUT_DIR = Path("datasets/processed/DOGEUSDT/processed_phase2")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_FILE = OUT_DIR / "DOGEUSDT_phase2.parquet"

# horizons in 15m units (anchor = 15m)
HORIZONS = {
    "15m": 1,
    "1h": 4,
    "6h": 24,
    "12h": 48,
    "24h": 96,
}

def create_targets():
    print("🚀 Building Phase-2 targets from Phase-1...")
    df = pd.read_parquet(PHASE1)
    # ensure anchor close exists
    if "15m_close" not in df.columns:
        raise RuntimeError("15m_close not found in phase1 dataset")

    for name, steps in HORIZONS.items():
        df[f"target_{name}"] = df["15m_close"].shift(-steps)

    # drop trailing rows with NaN targets
    df = df.iloc[:-max(HORIZONS.values())].copy()

    # create direction labels (target > current close)
    # For each row i, current_close is df['15m_close'].iloc[i]
    for name in HORIZONS.keys():
        df[f"dir_{name}"] = (df[f"target_{name}"] > df["15m_close"]).astype(int)

    df = df.dropna().reset_index(drop=False)  # keep time index column (open_time or 15m_timestamp) if present

    df.to_parquet(OUT_FILE)
    print(f"✅ Saved Phase-2 dataset: {OUT_FILE} -> shape {df.shape}")

if __name__ == "__main__":
    create_targets()
