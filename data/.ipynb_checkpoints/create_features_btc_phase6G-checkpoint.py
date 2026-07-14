# data/create_features_btc_phase6G.py
"""
Create Phase-6G dataset for BTCUSDT (focus on 1h/6h/12h/24h targets).
Will prefer existing Phase-6C/Phase-4/Phase-1 files if available.
Output: datasets/processed_phase6G/BTCUSDT_phase6G.parquet
"""
from pathlib import Path
import pandas as pd
import numpy as np

# try to reuse previously created feature set if present
CANDIDATES = [
    Path("datasets/processed_phase6C/BTCUSDT_phase6C.parquet"),
    Path("datasets/processed_phase4/BTCUSDT_phase4.parquet"),
    Path("datasets/processed_phase1/BTCUSDT_phase1.parquet"),
    Path("datasets/processed/BTCUSDT_multi.parquet"),
]

OUT_DIR = Path("datasets/processed_phase6G")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_FILE = OUT_DIR / "BTCUSDT_phase6G.parquet"

HORIZONS = {
    "1h": 4,    # anchor 15m units -> 1h = 4 * 15m
    "6h": 24,
    "12h": 48,
    "24h": 96,
}

def load_best():
    for p in CANDIDATES:
        if p.exists():
            print(f"ℹ️ Loading source: {p}")
            return pd.read_parquet(p)
    raise FileNotFoundError("No candidate phase files found. Run earlier feature scripts to produce phase1/4/6C data.")

def ensure_numeric_cols(df):
    # cast numeric-like columns that may be object due to indexing
    for c in df.columns:
        if df[c].dtype == object:
            try:
                df[c] = pd.to_numeric(df[c])
            except Exception:
                # leave timestamps as-is
                pass
    return df

def create():
    df = load_best()
    df = ensure_numeric_cols(df)

    # ensure we have 15m_close column (anchor). If not, try to find a close column
    if "15m_close" not in df.columns:
        possible = [c for c in df.columns if c.endswith("_close")]
        if not possible:
            raise RuntimeError("No anchor close column found (15m_close or *_close).")
        anchor = possible[0]
        df = df.rename(columns={anchor: "15m_close"})
        print(f"⚠️ 15m_close not found — renamed {anchor} -> 15m_close")

    # Build absolute target close + percent and direction only for desired horizons
    for name, steps in HORIZONS.items():
        # future close (absolute)
        df[f"target_{name}"] = df["15m_close"].shift(-steps)
        df[f"target_pct_{name}"] = (df[f"target_{name}"] - df["15m_close"]) / df["15m_close"] * 100.0
        df[f"dir_{name}"] = (df[f"target_pct_{name}"] > 0).astype(int)

    max_shift = max(HORIZONS.values())
    df = df.iloc[:-max_shift].copy()

    # fill indicators sensibly
    df = df.ffill().bfill()
    df = df.dropna().reset_index(drop=True)

    print(f"✅ Final Phase-6G dataframe shape: {df.shape}")
    df.to_parquet(OUT_FILE)
    print(f"✅ Saved Phase-6G parquet → {OUT_FILE}")

if __name__ == "__main__":
    create()
