# data/create_features_btc_phase6B.py
"""
Create Phase-6B dataset for BTCUSDT
- Based on Phase-1 file
- Generates indicators for 15m, 1h, 1d
- Builds % change + direction targets for 1h, 6h, 12h, 24h only
"""
from pathlib import Path
import pandas as pd
import numpy as np
import ta

PHASE1 = Path("datasets/processed_phase1/BTCUSDT_phase1.parquet")
OUT_DIR = Path("datasets/processed_phase6B")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_FILE = OUT_DIR / "BTCUSDT_phase6B.parquet"

HORIZONS = {"1h": 4, "6h": 24, "12h": 48, "24h": 96}

def compute_indicators(df, prefix):
    out = pd.DataFrame(index=df.index)
    out[f"{prefix}ema8"] = ta.trend.ema_indicator(df["close"], 8)
    out[f"{prefix}ema21"] = ta.trend.ema_indicator(df["close"], 21)
    macd = ta.trend.MACD(df["close"])
    out[f"{prefix}macd"] = macd.macd()
    out[f"{prefix}macd_signal"] = macd.macd_signal()
    out[f"{prefix}macd_hist"] = macd.macd_diff()
    out[f"{prefix}rsi14"] = ta.momentum.rsi(df["close"], 14)
    out[f"{prefix}atr14"] = ta.volatility.average_true_range(df["high"], df["low"], df["close"], 14)
    out[f"{prefix}adx14"] = ta.trend.adx(df["high"], df["low"], df["close"], 14)
    out[f"{prefix}obv"] = ta.volume.on_balance_volume(df["close"], df["volume"])
    out[f"{prefix}ema_cross"] = (out[f"{prefix}ema8"] > out[f"{prefix}ema21"]).astype(int)
    return out

def create_phase6B():
    df = pd.read_parquet(PHASE1)
    print("✅ Loaded Phase-1:", df.shape)

    df15 = df[[c for c in df.columns if c.startswith("15m_")]].copy()
    df1h = df[[c for c in df.columns if c.startswith("1h_")]].copy()
    df1d = df[[c for c in df.columns if c.startswith("1d_")]].copy()

    ind15 = compute_indicators(df15.rename(columns=lambda x: x.replace("15m_", "")), "15m_")
    ind1h = compute_indicators(df1h.rename(columns=lambda x: x.replace("1h_", "")), "1h_")
    ind1d = compute_indicators(df1d.rename(columns=lambda x: x.replace("1d_", "")), "1d_")

    merged = pd.concat([df, ind15, ind1h, ind1d], axis=1)

    for name, steps in HORIZONS.items():
        merged[f"target_{name}"] = merged["15m_close"].shift(-steps)
        merged[f"target_pct_{name}"] = (
            (merged[f"target_{name}"] - merged["15m_close"]) / merged["15m_close"] * 100
        )
        merged[f"dir_{name}"] = (merged[f"target_pct_{name}"] > 0).astype(int)

    merged = merged.iloc[:-max(HORIZONS.values())]
    merged.fillna(method="ffill", inplace=True)
    merged.fillna(method="bfill", inplace=True)
    merged.reset_index(drop=True, inplace=True)

    merged.to_parquet(OUT_FILE)
    print(f"✅ Saved Phase-6B dataset: {OUT_FILE}, shape={merged.shape}")

if __name__ == "__main__":
    create_phase6B()
