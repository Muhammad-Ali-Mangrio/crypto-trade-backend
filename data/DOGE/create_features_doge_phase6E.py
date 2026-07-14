# data/create_features_doge_phase6E.py
"""
Create Phase-6E feature dataset for DOGEUSDT.
- Loads Phase-1 merged multi-timeframe file:
    datasets/processed_phase1/DOGEUSDT_phase1.parquet
- Computes indicators for anchor 15m plus 1h/4h/1d where available.
- Builds percent-change regression targets and binary dir labels for:
    1h, 6h, 12h, 24h (anchor remains 15m)
- Saves to: datasets/processed_phase6E/DOGEUSDT_phase6E.parquet (and CSV fallback).
"""
from pathlib import Path
import pandas as pd
import numpy as np

try:
    import ta
except Exception as e:
    raise RuntimeError("Install 'ta' (pip install ta) before running.") from e

PHASE1 = Path("datasets/processed/DOGEUSDT/processed_phase1/DOGEUSDT_phase1.parquet")
OUT_DIR = Path("datasets/processed/DOGEUSDT/processed_phase6E")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_FILE = OUT_DIR / "DOGEUSDT_phase6E.parquet"
OUT_CSV = OUT_DIR / "DOGEUSDT_phase6E.csv"

# horizons in 15m units (anchor is 15m)
HORIZONS = {
    "1h": 4,
    "6h": 24,
    "12h": 48,
    "24h": 96,
}


def _safe_write(df, path):
    try:
        df.to_parquet(path)
        return True
    except Exception:
        df.to_csv(OUT_CSV, index=False)
        return False


def compute_indicators(df_ohlcv, prefix):
    """
    df_ohlcv: DataFrame with columns like '15m_open', '15m_high'... OR simple open/high/low/close/volume
    prefix: e.g., '15m_' or '1h_'
    returns DataFrame with indicator columns prefixed.
    """
    df = df_ohlcv.copy()
    # normalize column names to simple names for ta functions
    rename_map = {}
    for col in ["open", "high", "low", "close", "volume"]:
        pref = prefix + col
        if pref in df.columns:
            rename_map[pref] = col
    if rename_map:
        df = df.rename(columns=rename_map)

    # If still missing required cols, return empty DataFrame of correct index
    if not all(c in df.columns for c in ("open", "high", "low", "close")):
        return pd.DataFrame(index=df.index)

    o = pd.DataFrame(index=df.index)

    # EMA
    o[f"{prefix}ema8"] = ta.trend.ema_indicator(df["close"], window=8)
    o[f"{prefix}ema21"] = ta.trend.ema_indicator(df["close"], window=21)

    # MACD
    macd = ta.trend.MACD(df["close"])
    o[f"{prefix}macd"] = macd.macd()
    o[f"{prefix}macd_sig"] = macd.macd_signal()
    o[f"{prefix}macd_hist"] = macd.macd_diff()

    # RSI
    o[f"{prefix}rsi14"] = ta.momentum.rsi(df["close"], window=14)

    # ATR
    o[f"{prefix}atr14"] = ta.volatility.average_true_range(df["high"], df["low"], df["close"], window=14)

    # ADX
    o[f"{prefix}adx14"] = ta.trend.adx(df["high"], df["low"], df["close"], window=14)

    # OBV
    vol = df["volume"] if "volume" in df.columns else pd.Series(0, index=df.index)
    o[f"{prefix}obv"] = ta.volume.on_balance_volume(df["close"], vol)

    # Volume ROC
    o[f"{prefix}volroc_5"] = vol.pct_change(5).fillna(0)

    # Price momentum features
    o[f"{prefix}close_pct_1"] = df["close"].pct_change(1).fillna(0)
    o[f"{prefix}close_pct_4"] = df["close"].pct_change(4).fillna(0)

    # EMA crossover numeric
    o[f"{prefix}ema8_gt_21"] = (o[f"{prefix}ema8"] > o[f"{prefix}ema21"]).astype(int)

    # fill small NAs for stability
    o.fillna(method="ffill", inplace=True)
    o.fillna(method="bfill", inplace=True)
    return o


def create_phase6e():
    if not PHASE1.exists():
        raise FileNotFoundError(f"Phase-1 file missing: {PHASE1} (run create_features_btc first)")

    print("🚀 Loading Phase-1 dataset...")
    df = pd.read_parquet(PHASE1)

    # 15m anchor columns must exist
    anchor_cols = [c for c in df.columns if c.startswith("15m_")]
    if not anchor_cols:
        raise RuntimeError("15m_ anchor columns not found in Phase-1 dataset.")

    print("ℹ️ Computing indicators (15m anchor + 1h + 4h + 1d)...")
    ind_15 = compute_indicators(df[[c for c in df.columns if c.startswith("15m_")]], "15m_")

    ind_1h = compute_indicators(df[[c for c in df.columns if c.startswith("1h_")]] if any(c.startswith("1h_") for c in df.columns) else pd.DataFrame(index=df.index), "1h_")
    ind_4h = compute_indicators(df[[c for c in df.columns if c.startswith("4h_")]] if any(c.startswith("4h_") for c in df.columns) else pd.DataFrame(index=df.index), "4h_")
    ind_1d = compute_indicators(df[[c for c in df.columns if c.startswith("1d_")]] if any(c.startswith("1d_") for c in df.columns) else pd.DataFrame(index=df.index), "1d_")

    merged = pd.concat([df, ind_15, ind_1h, ind_4h, ind_1d], axis=1)

    print("ℹ️ Building targets for horizons:", ", ".join(HORIZONS.keys()))
    for name, steps in HORIZONS.items():
        # future absolute close (from anchor close)
        merged[f"target_{name}"] = merged["15m_close"].shift(-steps)
        merged[f"target_pct_{name}"] = (merged[f"target_{name}"] - merged["15m_close"]) / merged["15m_close"] * 100.0
        merged[f"dir_{name}"] = (merged[f"target_pct_{name}"] > 0).astype(int)

    max_steps = max(HORIZONS.values())
    merged = merged.iloc[:-max_steps].copy()

    # fill indicator NaNs conservatively
    merged.fillna(method="ffill", inplace=True)
    merged.fillna(method="bfill", inplace=True)
    merged = merged.dropna().reset_index(drop=True)

    print(f"✅ Final Phase-6E dataframe shape: {merged.shape}")
    ok = _safe_write(merged, OUT_FILE)
    if ok:
        print(f"✅ Saved Phase-6E parquet → {OUT_FILE}")
    else:
        print(f"⚠️ Parquet write failed — CSV fallback saved → {OUT_CSV}")


if __name__ == "__main__":
    create_phase6e()
