# data/create_features_doge_phase4.py
"""
Create Phase-4 features for DOGEUSDT:
- Loads existing Phase-1 merged multi-timeframe file:
    datasets/processed_phase1/DOGEUSDT_phase1.parquet
- Computes technical indicators (15m anchor + 1h + 1d where available)
- Builds % change regression targets and dir labels for:
    15m, 1h, 6h, 12h, 24h  (anchor = 15m)
- Saves datasets/processed_phase4/DOGEUSDT_phase4.parquet (and CSV fallback)
"""
from pathlib import Path
import pandas as pd
import numpy as np

# require ta library
try:
    import ta
except Exception as e:
    raise RuntimeError("Please install 'ta' package (pip install ta) before running this script.") from e

PHASE1 = Path("datasets/processed/DOGEUSDT/processed_phase1/DOGEUSDT_phase1.parquet")
OUT_DIR = Path("datasets/processed/DOGEUSDT/processed_phase4")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_FILE = OUT_DIR / "DOGEUSDT_phase4.parquet"
OUT_CSV = OUT_DIR / "DOGEUSDT_phase4.csv"

# horizons in 15m units
HORIZONS = {
    "15m": 1,
    "1h": 4,
    "6h": 24,
    "12h": 48,
    "24h": 96,
}

def _safe_parquet_write(df, path):
    try:
        df.to_parquet(path)
        return True
    except Exception:
        # fallback to csv
        df.to_csv(OUT_CSV, index=False)
        return False

def compute_indicators_on(df_ohlcv, prefix):
    """
    df_ohlcv: DataFrame with columns open, high, low, close, volume
    prefix: string prefix to add (e.g., '15m_')
    returns DataFrame of new indicator columns with prefix applied
    """
    # ensure correct columns exist
    df = df_ohlcv.rename(columns={f"{prefix}open":"open", f"{prefix}high":"high", f"{prefix}low":"low", f"{prefix}close":"close", f"{prefix}volume":"volume"}, errors="ignore")
    # If keys have already been simple names (open/high) keep them:
    cols = ["open","high","low","close","volume"]
    if not all(c in df.columns for c in cols):
        # try without renaming if prefix not part of names
        df = df_ohlcv.copy()
    out = pd.DataFrame(index=df.index)

    # EMA short/long
    out[f"{prefix}ema8"] = ta.trend.ema_indicator(df["close"], window=8)
    out[f"{prefix}ema21"] = ta.trend.ema_indicator(df["close"], window=21)

    # MACD
    macd = ta.trend.MACD(df["close"])
    out[f"{prefix}macd"] = macd.macd()
    out[f"{prefix}macd_signal"] = macd.macd_signal()
    out[f"{prefix}macd_hist"] = macd.macd_diff()

    # RSI
    out[f"{prefix}rsi14"] = ta.momentum.rsi(df["close"], window=14)

    # ATR (volatility)
    out[f"{prefix}atr14"] = ta.volatility.average_true_range(df["high"], df["low"], df["close"], window=14)

    # ADX
    out[f"{prefix}adx14"] = ta.trend.adx(df["high"], df["low"], df["close"], window=14)

    # OBV
    out[f"{prefix}obv"] = ta.volume.on_balance_volume(df["close"], df.get("volume", pd.Series(0, index=df.index)))

    # Volume ROC (rate of change)
    out[f"{prefix}volroc_5"] = df.get("volume", pd.Series(0, index=df.index)).pct_change(5).fillna(0)

    # Price momentum: differences
    out[f"{prefix}close_pct_1"] = df["close"].pct_change(1).fillna(0)
    out[f"{prefix}close_pct_4"] = df["close"].pct_change(4).fillna(0)

    # EMA crossover signal (numeric)
    out[f"{prefix}ema8_gt_21"] = (out[f"{prefix}ema8"] > out[f"{prefix}ema21"]).astype(int)

    return out

def create_phase4():
    if not PHASE1.exists():
        raise FileNotFoundError(f"Phase1 file missing: {PHASE1} — run create_features_btc first.")
    print("🚀 Loading Phase-1 dataset...")
    df = pd.read_parquet(PHASE1)

    # Use the 15m anchor columns (must exist)
    anchor_cols = [c for c in df.columns if c.startswith("15m_")]
    if not anchor_cols:
        raise RuntimeError("15m_ anchor columns not found in phase1 dataset.")

    print("ℹ️ Computing indicators for 15m (anchor) and 1h/1d where available...")
    # prepare 15m ohlcv DataFrame
    df_anchor = df[[c for c in df.columns if c.startswith("15m_")]].copy()
    df_anchor.columns = [c.replace("15m_", "15m_") for c in df_anchor.columns]  # keep names

    ind_15 = compute_indicators_on(df_anchor, "15m_")

    # also compute 1h indicators if present
    ind_1h = pd.DataFrame(index=df.index)
    if any(c.startswith("1h_") for c in df.columns):
        df_1h = df[[c for c in df.columns if c.startswith("1h_")]].copy()
        ind_1h = compute_indicators_on(df_1h, "1h_")

    # compute 1d indicators if present (1d = daily)
    ind_1d = pd.DataFrame(index=df.index)
    if any(c.startswith("1d_") for c in df.columns):
        df_1d = df[[c for c in df.columns if c.startswith("1d_")]].copy()
        ind_1d = compute_indicators_on(df_1d, "1d_")

    # concat indicators to the original phase1 dataframe (do not drop existing columns)
    merged = pd.concat([df, ind_15, ind_1h, ind_1d], axis=1)

    print("ℹ️ Building regression % change targets and dir labels for horizons:", ", ".join(HORIZONS.keys()))
    # future close price target (absolute)
    for name, steps in HORIZONS.items():
        merged[f"target_{name}"] = merged["15m_close"].shift(-steps)
        # percent change target (regression): (future_close - current_close)/current_close * 100
        merged[f"target_pct_{name}"] = (merged[f"target_{name}"] - merged["15m_close"]) / merged["15m_close"] * 100.0
        merged[f"dir_{name}"] = (merged[f"target_pct_{name}"] > 0).astype(int)

    max_steps = max(HORIZONS.values())
    merged = merged.iloc[:-max_steps].copy()

    # fill or drop NaNs introduced by indicators; forward fill then drop remaining
    merged.fillna(method="ffill", inplace=True)
    merged.fillna(method="bfill", inplace=True)
    merged = merged.dropna().reset_index(drop=True)

    print(f"✅ Final Phase-4 dataframe shape: {merged.shape}")
    ok = _safe_parquet_write(merged, OUT_FILE)
    if ok:
        print(f"✅ Saved Phase-4 parquet → {OUT_FILE}")
    else:
        print(f"⚠️ parquet write failed — CSV fallback saved → {OUT_CSV}")

if __name__ == "__main__":
    create_phase4()
