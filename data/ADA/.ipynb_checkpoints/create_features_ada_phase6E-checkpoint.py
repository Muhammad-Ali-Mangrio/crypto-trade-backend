# data/create_features_ada_phase6E.py
"""
Create Phase-6E feature dataset for ADAUSDT.
Now produces the exact same structure as BTCUSDT_phase6E (101 columns).
- Loads Phase-1 merged multi-timeframe file:
    datasets/processed_phase1/ADAUSDT_phase1.parquet
- Computes indicators for anchor 15m plus 1h/4h/1d where available.
- Builds percent-change regression targets and binary dir labels for:
    1h, 6h, 12h, 24h (anchor remains 15m)
- Adds legacy-style BTC columns: 'future_1h_close' and 'direction_1h'
- Saves to: datasets/processed/ADAUSDT/processed_phase6E/ADAUSDT_phase6E.parquet
"""

from pathlib import Path
import pandas as pd
import numpy as np

try:
    import ta
except Exception as e:
    raise RuntimeError("Install 'ta' (pip install ta) before running.") from e

PHASE1 = Path("datasets/processed/ADAUSDT/processed_phase1/ADAUSDT_phase1.parquet")
OUT_DIR = Path("datasets/processed/ADAUSDT/processed_phase6E")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_FILE = OUT_DIR / "ADAUSDT_phase6E.parquet"
OUT_CSV = OUT_DIR / "ADAUSDT_phase6E.csv"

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
    Compute a consistent set of TA indicators per timeframe.
    """
    df = df_ohlcv.copy()
    rename_map = {}
    for col in ["open", "high", "low", "close", "volume"]:
        pref = prefix + col
        if pref in df.columns:
            rename_map[pref] = col
    if rename_map:
        df = df.rename(columns=rename_map)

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

    # Price momentum
    o[f"{prefix}close_pct_1"] = df["close"].pct_change(1).fillna(0)
    o[f"{prefix}close_pct_4"] = df["close"].pct_change(4).fillna(0)

    # EMA crossover (binary)
    o[f"{prefix}ema8_gt_21"] = (o[f"{prefix}ema8"] > o[f"{prefix}ema21"]).astype(int)

    o.fillna(method="ffill", inplace=True)
    o.fillna(method="bfill", inplace=True)
    return o


def create_phase6e():
    if not PHASE1.exists():
        raise FileNotFoundError(f"Phase-1 file missing: {PHASE1}")

    print("🚀 Loading Phase-1 dataset...")
    df = pd.read_parquet(PHASE1)

    anchor_cols = [c for c in df.columns if c.startswith("15m_")]
    if not anchor_cols:
        raise RuntimeError("15m_ anchor columns not found in Phase-1 dataset.")

    print("ℹ️ Computing indicators (15m anchor + 1h + 4h + 1d)...")
    ind_15 = compute_indicators(df[[c for c in df.columns if c.startswith("15m_")]], "15m_")
    ind_1h = compute_indicators(df[[c for c in df.columns if c.startswith("1h_")]], "1h_")
    ind_4h = compute_indicators(df[[c for c in df.columns if c.startswith("4h_")]], "4h_")
    ind_1d = compute_indicators(df[[c for c in df.columns if c.startswith("1d_")]], "1d_")

    merged = pd.concat([df, ind_15, ind_1h, ind_4h, ind_1d], axis=1)

    print("ℹ️ Building targets for horizons:", ", ".join(HORIZONS.keys()))
    for name, steps in HORIZONS.items():
        merged[f"target_{name}"] = merged["15m_close"].shift(-steps)
        merged[f"target_pct_{name}"] = (
            (merged[f"target_{name}"] - merged["15m_close"]) / merged["15m_close"] * 100.0
        )
        merged[f"dir_{name}"] = (merged[f"target_pct_{name}"] > 0).astype(int)

    # --- BTC compatibility section ---
    merged["future_1h_close"] = merged["target_1h"]
    merged["direction_1h"] = merged["dir_1h"]

    # Trim lookahead rows
    max_steps = max(HORIZONS.values())
    merged = merged.iloc[:-max_steps].copy()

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
