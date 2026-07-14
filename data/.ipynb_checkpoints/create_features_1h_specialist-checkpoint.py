# data/create_features_1h_specialist.py
"""
Create Phase-6S (1h-specialist) feature file for BTCUSDT.
Reads an existing multi-timeframe file (phase4 or phase6C),
adds short-term features (deltas, short moving averages, momentum)
and saves datasets/processed_phase6s/BTCUSDT_phase6s.parquet
"""
from pathlib import Path
import pandas as pd
import numpy as np

PHASE4 = Path("datasets/processed_phase4/BTCUSDT_phase4.parquet")
PHASE6C = Path("datasets/processed_phase6C/BTCUSDT_phase6C.parquet")
OUT_DIR = Path("datasets/processed_phase6s")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_FILE = OUT_DIR / "BTCUSDT_phase6s.parquet"

def load_best():
    if PHASE6C.exists():
        return pd.read_parquet(PHASE6C)
    if PHASE4.exists():
        return pd.read_parquet(PHASE4)
    raise FileNotFoundError("Need phase4 or phase6C parquet. Run earlier feature scripts first.")

def add_short_features(df):
    # work on copy
    df = df.copy()
    # anchor close = 15m_close
    close = df["15m_close"].astype(float)

    # 1) short deltas (last 1,2,4 15m steps -> captures recent momentum)
    df["delta_1"] = close.diff(1).fillna(0)
    df["delta_2"] = close.diff(2).fillna(0)
    df["delta_4"] = close.diff(4).fillna(0)

    # 2) pct deltas
    df["delta_1_pct"] = df["delta_1"] / close.replace(0, np.nan).fillna(method="ffill")
    df["delta_2_pct"] = df["delta_2"] / close.replace(0, np.nan).fillna(method="ffill")
    df["delta_4_pct"] = df["delta_4"] / close.replace(0, np.nan).fillna(method="ffill")

    # 3) short moving averages (15m windows)
    df["ma_3"] = close.rolling(3).mean().fillna(method="bfill")
    df["ma_6"] = close.rolling(6).mean().fillna(method="bfill")
    df["ma_12"] = close.rolling(12).mean().fillna(method="bfill")

    # 4) vol features (short)
    vol = df.get("15m_volume", pd.Series(0, index=df.index)).astype(float)
    df["vol_ma_3"] = vol.rolling(3).mean().fillna(0)
    df["vol_ma_6"] = vol.rolling(6).mean().fillna(0)

    # 5) momentum ratios
    df["ma3_minus_ma6"] = df["ma_3"] - df["ma_6"]
    df["ma6_minus_ma12"] = df["ma_6"] - df["ma_12"]

    # 6) normalized recent std (volatility)
    df["close_std_6"] = close.rolling(6).std().fillna(0)
    df["close_std_12"] = close.rolling(12).std().fillna(0)

    # 7) include already-computed technicals if present (e.g., rsi/macd)
    # nothing to do — they will be kept automatically.

    # drop rows with NaN at the end after shifts
    df = df.dropna().reset_index(drop=True)
    return df

def main():
    print("🚀 Loading previous features...")
    df = load_best()
    print("ℹ️ Input shape:", df.shape)
    df2 = add_short_features(df)
    print("ℹ️ Output shape:", df2.shape)
    df2.to_parquet(OUT_FILE)
    print("✅ Saved Phase-6S parquet →", OUT_FILE)

if __name__ == "__main__":
    main()
