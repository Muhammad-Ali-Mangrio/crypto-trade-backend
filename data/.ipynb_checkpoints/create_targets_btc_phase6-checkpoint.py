# data/create_targets_btc_phase6.py
"""
Create Phase-6 dataset for BTCUSDT (targets only: 1h,6h,12h,24h)
- Reads: datasets/processed_phase1/BTCUSDT_phase1.parquet
- Writes: datasets/processed_phase6/BTCUSDT_phase6.parquet
- Neutral threshold (pct) default 0.001 -> ±0.1%
"""
from pathlib import Path
import pandas as pd
import numpy as np

IN = Path("datasets/processed_phase1/BTCUSDT_phase1.parquet")
OUT_DIR = Path("datasets/processed_phase6")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT = OUT_DIR / "BTCUSDT_phase6.parquet"

# horizons (in 15m units)
HORIZONS = {
    "1h": 4,
    "6h": 24,
    "12h": 48,
    "24h": 96
}

# neutral threshold (fractional). Default 0.001 = 0.1%
NEUTRAL_THR = 0.001

def main():
    if not IN.exists():
        raise FileNotFoundError(f"{IN} not found. Make sure phase1 dataset exists.")
    df = pd.read_parquet(IN)
    # base anchor close (we'll use 15m_close as anchor)
    if "15m_close" not in df.columns:
        raise RuntimeError("15m_close column not found in phase1 dataset.")
    base = df["15m_close"].astype(float)

    for name, step in HORIZONS.items():
        tgt_col = f"target_pct_{name}"
        dir_col = f"dir_{name}"
        # pct change at step ahead
        pct = (base.shift(-step) - base) / base
        df[tgt_col] = pct
        # direction with neutral zone: 1 for up, 0 for down, -1 for neutral
        cond_up = pct > NEUTRAL_THR
        cond_dn = pct < -NEUTRAL_THR
        dir_vals = np.full(len(df), -1, dtype=int)  # neutral default
        dir_vals[cond_up.fillna(False).values] = 1
        dir_vals[cond_dn.fillna(False).values] = 0
        df[dir_col] = dir_vals

    # drop final rows where we don't have future targets (shift produced NaNs)
    df = df.dropna(subset=[f"target_pct_{h}" for h in HORIZONS.keys()])

    # save
    df.to_parquet(OUT, index=False)
    print("✅ Phase-6 target dataset created:", OUT)
    # summary
    for h in HORIZONS:
        counts = df[f"dir_{h}"].value_counts(dropna=False).to_dict()
        print(f"{h} dir counts:", counts)

if __name__ == "__main__":
    main()
