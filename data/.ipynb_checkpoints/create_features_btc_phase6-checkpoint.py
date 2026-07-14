# data/create_features_btc_phase6.py
"""
Phase-6 feature builder (BTCUSDT) — Mixed hybrid: uses 15m anchor + 1h + 4h + 1d indicators.
Produces targets for: 1h, 6h, 12h, 24h (NO 15m).
Saves → datasets/processed_phase6/BTCUSDT_phase6.parquet (CSV fallback).
"""
from pathlib import Path
import pandas as pd
import numpy as np

try:
    import ta
except Exception as e:
    raise RuntimeError("Install 'ta' package first: pip install ta") from e

PHASE1 = Path("datasets/processed_phase1/BTCUSDT_phase1.parquet")
OUT_DIR = Path("datasets/processed_phase6")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_FILE = OUT_DIR / "BTCUSDT_phase6.parquet"
OUT_CSV = OUT_DIR / "BTCUSDT_phase6.csv"

# horizons (in 15m units): 1h=4, 6h=24, 12h=48, 24h=96
HORIZONS = {"1h": 4, "6h": 24, "12h": 48, "24h": 96}

def compute_indicators_on(df_ohlcv, prefix):
    """Compute a set of technical indicators on a DataFrame that contains open/high/low/close/volume columns.
       prefix: string e.g. '15m_' or '1h_' - the function will create columns named prefix+indicator.
    """
    df = df_ohlcv.copy()
    # try to detect column names
    colmap = {}
    for base in ("open", "high", "low", "close", "volume"):
        candidates = [c for c in df.columns if c.endswith(base) or c == base or c.startswith(prefix + base)]
        if candidates:
            colmap[base] = candidates[0]
    # need at least close
    if "close" not in colmap:
        raise RuntimeError(f"Missing close column for prefix {prefix}")

    close = df[colmap["close"]]
    high = df[colmap["high"]] if "high" in colmap else close
    low  = df[colmap["low"]] if "low" in colmap else close
    vol  = df[colmap["volume"]] if "volume" in colmap else pd.Series(0, index=df.index)

    out = pd.DataFrame(index=df.index)

    out[f"{prefix}ema8"] = ta.trend.ema_indicator(close, window=8)
    out[f"{prefix}ema21"] = ta.trend.ema_indicator(close, window=21)
    macd = ta.trend.MACD(close)
    out[f"{prefix}macd"] = macd.macd()
    out[f"{prefix}macd_sig"] = macd.macd_signal()
    out[f"{prefix}rsi14"] = ta.momentum.rsi(close, window=14)
    out[f"{prefix}atr14"] = ta.volatility.average_true_range(high, low, close, window=14)
    out[f"{prefix}adx14"] = ta.trend.adx(high, low, close, window=14)
    out[f"{prefix}obv"] = ta.volume.on_balance_volume(close, vol)
    out[f"{prefix}volroc_5"] = vol.pct_change(5).fillna(0)
    out[f"{prefix}close_pct_1"] = close.pct_change(1).fillna(0)
    out[f"{prefix}close_pct_4"] = close.pct_change(4).fillna(0)
    out[f"{prefix}ema8_gt_21"] = (out[f"{prefix}ema8"] > out[f"{prefix}ema21"]).astype(int)

    # Fill NaNs locally to avoid huge drop
    out = out.fillna(method="ffill").fillna(method="bfill").fillna(0)
    return out

def create_phase6():
    if not PHASE1.exists():
        raise FileNotFoundError(f"Phase1 file missing: {PHASE1} — run Phase1 builder first.")
    print("🚀 Loading Phase-1 dataset...")
    df = pd.read_parquet(PHASE1)

    # Ensure anchor 15m exists
    if not any(c.startswith("15m_") for c in df.columns):
        raise RuntimeError("15m_ anchor columns not found in Phase-1 dataset.")

    print("ℹ️ Computing indicators for 15m (anchor), 1h, 4h and 1d (if present)...")
    # prepare 15m, 1h, 4h, 1d slices if present
    df_15m = df[[c for c in df.columns if c.startswith("15m_")]].copy()
    # normalize names to open/high/low/close/volume for indicator function
    df_15m = df_15m.rename(columns=lambda c: c.replace("15m_", ""))
    ind_15 = compute_indicators_on(df_15m, "15m_")

    ind_1h = pd.DataFrame(index=df.index)
    if any(c.startswith("1h_") for c in df.columns):
        df_1h = df[[c for c in df.columns if c.startswith("1h_")]].copy()
        df_1h = df_1h.rename(columns=lambda c: c.replace("1h_", ""))
        ind_1h = compute_indicators_on(df_1h, "1h_")

    ind_4h = pd.DataFrame(index=df.index)
    if any(c.startswith("4h_") for c in df.columns):
        df_4h = df[[c for c in df.columns if c.startswith("4h_")]].copy()
        df_4h = df_4h.rename(columns=lambda c: c.replace("4h_", ""))
        ind_4h = compute_indicators_on(df_4h, "4h_")

    ind_1d = pd.DataFrame(index=df.index)
    if any(c.startswith("1d_") for c in df.columns):
        df_1d = df[[c for c in df.columns if c.startswith("1d_")]].copy()
        df_1d = df_1d.rename(columns=lambda c: c.replace("1d_", ""))
        ind_1d = compute_indicators_on(df_1d, "1d_")

    # concat indicators to the original dataframe
    merged = pd.concat([df, ind_15.add_prefix(""), ind_1h.add_prefix(""), ind_4h.add_prefix(""), ind_1d.add_prefix("")], axis=1)

    print("ℹ️ Building targets for horizons:", ", ".join(HORIZONS.keys()))
    # use 15m_close as anchor (exists in phase1)
    if "15m_close" not in merged.columns:
        raise RuntimeError("15m_close not found in merged data; cannot build targets.")

    for name, steps in HORIZONS.items():
        merged[f"target_{name}"] = merged["15m_close"].shift(-steps)
        merged[f"target_pct_{name}"] = (merged[f"target_{name}"] - merged["15m_close"]) / merged["15m_close"] * 100.0
        merged[f"dir_{name}"] = (merged[f"target_pct_{name}"] > 0).astype(int)

    max_steps = max(HORIZONS.values())
    merged = merged.iloc[:-max_steps].copy()

    # Final cleaning
    merged = merged.fillna(method="ffill").fillna(method="bfill")
    merged = merged.dropna().reset_index(drop=True)

    print(f"✅ Final Phase-6 dataframe shape: {merged.shape}")
    try:
        merged.to_parquet(OUT_FILE)
        print(f"✅ Saved Phase-6 parquet → {OUT_FILE}")
    except Exception:
        merged.to_csv(OUT_CSV, index=False)
        print(f"⚠️ parquet write failed — CSV fallback saved → {OUT_CSV}")

if __name__ == "__main__":
    create_phase6()
