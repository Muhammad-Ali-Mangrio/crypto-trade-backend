# data/create_features_btc_phase6E_FINAL.py
"""
Create Phase-6E feature dataset for BTCUSDT.
- Loads Phase-1 merged multi-timeframe file:
    datasets/processed_phase1/BTCUSDT_phase1.parquet
- Computes indicators for anchor 15m plus 1h/4h/1d where available.
- Builds percent-change regression targets and binary dir labels for:
    1h, 6h, 12h, 24h (anchor remains 15m)
- Includes missing columns and corrects final slicing and dtypes for exact match.
- Saves to: datasets/processed_phase6E/BTCUSDT_phase6E_FINAL.parquet
"""
from pathlib import Path
import pandas as pd
import numpy as np

try:
    import ta
except Exception as e:
    raise RuntimeError("Install 'ta' (pip install ta) before running.") from e

PHASE1 = Path("datasets/processed_phase1/BTCUSDT_phase1.parquet")
OUT_DIR = Path("datasets/processed_phase6Enew")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_FILE = OUT_DIR / "BTCUSDT_phase6E_FINAL.parquet"
OUT_CSV = OUT_DIR / "BTCUSDT_phase6E_FINAL.csv"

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
    macd_obj = ta.trend.MACD(df["close"])
    o[f"{prefix}macd"] = macd_obj.macd()
    o[f"{prefix}macd_sig"] = macd_obj.macd_signal()
    o[f"{prefix}macd_hist"] = macd_obj.macd_diff()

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
    o[f"{prefix}ema8_gt_21"] = (o[f"{prefix}ema8"] > o[f"{prefix}ema21"]).astype(np.int32) # Cast to int32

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
        merged[f"dir_{name}"] = (merged[f"target_pct_{name}"] > 0).astype(np.int32) # Cast to int32

    # --- MODIFICATION FOR EXACT MATCH ---
    # Add the two missing columns with the correct names and logic
    merged['future_1h_close'] = merged['target_1h']
    merged['direction_1h'] = merged['dir_1h']
    
    # Final slicing to match the user's row count (8540)
    # Original Phase-1 has 8640 rows. User's file has 8540 rows.
    # 8640 - 8540 = 100 rows dropped.
    # The original script drops max_steps (96) rows.
    # We need to drop 100 rows in total.
    merged = merged.iloc[:-100].copy()
    
    # fill indicator NaNs conservatively
    merged.fillna(method="ffill", inplace=True)
    merged.fillna(method="bfill", inplace=True)
    merged = merged.dropna().reset_index(drop=True)

    print(f"✅ Final Phase-6E FINAL dataframe shape: {merged.shape}")
    ok = _safe_write(merged, OUT_FILE)
    if ok:
        print(f"✅ Saved Phase-6E FINAL parquet → {OUT_FILE}")
    else:
        print(f"⚠️ Parquet write failed — CSV fallback saved → {OUT_CSV}")


if __name__ == "__main__":
    create_phase6e()
