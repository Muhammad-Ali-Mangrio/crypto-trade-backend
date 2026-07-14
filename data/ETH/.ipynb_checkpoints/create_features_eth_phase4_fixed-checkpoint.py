# data/create_features_eth_phase4_fixed.py
"""
Fixed Phase-4 feature builder for ETHUSDT.

Key fixes vs original:
- Computes TA indicators on each source timeframe *separately* (15m, 1h, 1d).
- Reindexes higher-timeframe indicators to the 15m index using backward-fill
  (ffill) of the last known higher-timeframe value aligned to the 15m timestamps.
  This is correct alignment and *does not* leak future info.
- Drops rows with indicator NaNs (causal windowing) instead of forward-filling them.
- Builds per-horizon regression targets using the correct future close (15m shifted)
  but uses *baseline close per-horizon* (e.g., 1h baseline for 6h+ horizons).
- Uses explicit direction thresholds per horizon so small noise isn't counted as "up".
- Exports both combined phase4 and separate per-horizon parquet files.
"""
from pathlib import Path
import pandas as pd
import numpy as np

try:
    import ta
except Exception as e:
    raise RuntimeError("Please install 'ta' package (pip install ta) before running this script.") from e

PHASE1 = Path("datasets/processed/ETHUSDT/processed_phase1/ETHUSDT_phase1.parquet")
OUT_DIR = Path("datasets/processed/ETHUSDT/processed_phase4_Fixed")
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_FILE = OUT_DIR / "ETHUSDT_phase4_fixed.parquet"
HORIZON_FILES = {
    "15m": OUT_DIR / "ETHUSDT_15m.parquet",
    "1h": OUT_DIR / "ETHUSDT_1h.parquet",
    "6h": OUT_DIR / "ETHUSDT_6h.parquet",
    "12h": OUT_DIR / "ETHUSDT_12h.parquet",
    "24h": OUT_DIR / "ETHUSDT_24h.parquet",
}

# horizons in 15m steps
HORIZONS = {
    "15m": 1,
    "1h": 4,
    "6h": 24,
    "12h": 48,
    "24h": 96,
}

# thresholds in percent (e.g., 0.05 -> 0.05%)
DIR_THRESHOLDS = {
    "15m": 0.02,   # 0.02%
    "1h": 0.05,    # 0.05%
    "6h": 0.20,    # 0.20%
    "12h": 0.40,   # 0.40%
    "24h": 0.70,   # 0.70%
}

def _safe_parquet_write(df, path):
    try:
        df.to_parquet(path)
        return True
    except Exception:
        csv_path = path.with_suffix(".csv")
        df.to_csv(csv_path, index=False)
        return False

def compute_indicators_on(df_ohlcv, prefix):
    """
    Compute indicators on a single timeframe OHLCV df.
    df_ohlcv: DataFrame with columns like 'close', 'open', 'high', 'low', 'volume'
    prefix: prefix to add to generated indicator column names (e.g. '15m_', '1h_')
    Returns DataFrame indexed same as df_ohlcv with indicator columns.
    """
    df = df_ohlcv.copy()
    out = pd.DataFrame(index=df.index)

    # Moving averages / EMAs
    out[f"{prefix}ema8"] = ta.trend.ema_indicator(df["close"], window=8)
    out[f"{prefix}ema21"] = ta.trend.ema_indicator(df["close"], window=21)

    # MACD
    macd = ta.trend.MACD(df["close"])
    out[f"{prefix}macd"] = macd.macd()
    out[f"{prefix}macd_signal"] = macd.macd_signal()
    out[f"{prefix}macd_hist"] = macd.macd_diff()

    # RSI
    out[f"{prefix}rsi14"] = ta.momentum.rsi(df["close"], window=14)

    # ATR
    out[f"{prefix}atr14"] = ta.volatility.average_true_range(df["high"], df["low"], df["close"], window=14)

    # ADX
    out[f"{prefix}adx14"] = ta.trend.adx(df["high"], df["low"], df["close"], window=14)

    # OBV
    if "volume" in df.columns:
        out[f"{prefix}obv"] = ta.volume.on_balance_volume(df["close"], df["volume"])
        out[f"{prefix}volroc_5"] = df["volume"].pct_change(5)
    else:
        out[f"{prefix}obv"] = 0.0
        out[f"{prefix}volroc_5"] = 0.0

    # Price momentum
    out[f"{prefix}close_pct_1"] = df["close"].pct_change(1)
    out[f"{prefix}close_pct_4"] = df["close"].pct_change(4)

    # EMA crossover numeric
    out[f"{prefix}ema8_gt_21"] = (out[f"{prefix}ema8"] > out[f"{prefix}ema21"]).astype(float)

    return out

def align_higher_tf_to_anchor(higher_df, anchor_index):
    """
    Reindex higher timeframe indicator df to the anchor index (15m),
    using forward-fill (ffill) to carry the last known higher-timeframe value
    to all 15m timestamps until the next higher timeframe sample.
    This aligns features causally (no future leakage).
    """
    # reindex to anchor, ffill to propagate last known higher-tf values
    aligned = higher_df.reindex(anchor_index, method="ffill")
    return aligned

def create_phase4_fixed():
    if not PHASE1.exists():
        raise FileNotFoundError(f"Phase1 file missing: {PHASE1} — run your Phase-1 creation first.")
    print("🚀 Loading Phase-1 dataset...")
    df = pd.read_parquet(PHASE1)

    # ensure anchor 15m columns exist
    if not any(c.startswith("15m_") for c in df.columns):
        raise RuntimeError("No 15m_ anchor columns found in phase1 dataset.")

    # Build small helper dataframes for each timeframe if available
    # We'll expect columns like '15m_open', '15m_high', '15m_low', '15m_close', '15m_volume'
    def extract_tf(df, tf_prefix):
        cols = [f for f in df.columns if f.startswith(tf_prefix)]
        if not cols:
            return None
        tmp = df[cols].copy()
        # rename to plain names for indicator functions
        rename_map = {}
        for c in tmp.columns:
            rename_map[c] = c.replace(tf_prefix, "")
        tmp.columns = [c.replace(tf_prefix, "") for c in tmp.columns]
        # keep index consistent with original df
        tmp.index = df.index
        return tmp

    df_15m = extract_tf(df, "15m_")
    df_1h = extract_tf(df, "1h_")  # may be None
    df_1d = extract_tf(df, "1d_")  # may be None

    print("ℹ️ Computing indicators on available timeframes (causal)...")
    ind_15 = compute_indicators_on(df_15m, "15m_")

    # compute indicators on 1h & 1d on their native index first
    ind_1h = pd.DataFrame(index=df.index)
    if df_1h is not None:
        # We expect df_1h rows to align in time with df_15m sparse; compute on df_1h then align
        # but indicators must be computed on the 1h series only.
        # Here we compute on the 1h series using its own rows but using the same index as phase1 (phase1 includes 1h cols aligned to 15m index already or to 1h index)
        # If the provided 1h columns are already aligned at the 15m index (i.e., repeated hourly values), compute directly
        # Otherwise, they should still work because compute_indicators_on only needs close/high/low/open arrays.
        # We'll compute indicators directly on df_1h and then align to 15m index via reindex(ffill).
        ind_1h_native = compute_indicators_on(df_1h, "1h_")
        # Align to 15m index using ffill of last known 1h value — causal alignment
        ind_1h = align_higher_tf_to_anchor(ind_1h_native, df_15m.index)

    ind_1d = pd.DataFrame(index=df.index)
    if df_1d is not None:
        ind_1d_native = compute_indicators_on(df_1d, "1d_")
        ind_1d = align_higher_tf_to_anchor(ind_1d_native, df_15m.index)

    # Build merged df that keeps original phase1 columns and adds indicators
    print("ℹ️ Merging indicators into main dataframe...")
    merged = pd.concat([df, ind_15, ind_1h, ind_1d], axis=1)

    # Determine the number of rows to drop at the end due to horizon shifting
    max_steps = max(HORIZONS.values())

    # Create future close (based on 15m_close shifts) for all horizons
    print("ℹ️ Building future close targets and baseline-aware percent changes...")
    # Ensure 15m_close exists
    if "15m_close" not in merged.columns:
        raise RuntimeError("Expected column '15m_close' in phase1 data.")

    # future close at each horizon (based on 15m indexing)
    for name, steps in HORIZONS.items():
        merged[f"future_close_{name}"] = merged["15m_close"].shift(-steps)

    # Choose baseline close column per horizon:
    # - 15m horizon baseline: 15m_close
    # - 1h horizon baseline: if 1h_close exists use aligned 1h_close, else use 15m_close
    # - 6h/12h/24h baseline: prefer 1h_close (aligned), fallback to 15m_close
    # For baseline we look for existing columns in phase1 (e.g., 1h_close, 1d_close) and use aligned versions if present.
    # Build a baseline_close_{horizon} column (value at current timestamp)
    baseline_cols = {}
    # if 1h_close available in original df, it is already present in merged (may be repeated at 15m index)
    has_1h_close = "1h_close" in merged.columns
    has_1d_close = "1d_close" in merged.columns

    for name in HORIZONS.keys():
        if name == "15m":
            merged[f"baseline_close_{name}"] = merged["15m_close"]
        elif name == "1h":
            if has_1h_close:
                merged[f"baseline_close_{name}"] = merged["1h_close"]
            else:
                merged[f"baseline_close_{name}"] = merged["15m_close"]
        else:  # 6h, 12h, 24h
            if has_1h_close:
                merged[f"baseline_close_{name}"] = merged["1h_close"]
            elif has_1d_close and name in ("24h",):
                merged[f"baseline_close_{name}"] = merged["1d_close"]
            else:
                merged[f"baseline_close_{name}"] = merged["15m_close"]

    # Now compute percent change targets and direction labels using thresholds (percent)
    for name in HORIZONS.keys():
        merged[f"target_pct_{name}"] = (merged[f"future_close_{name}"] - merged[f"baseline_close_{name}"]) / merged[f"baseline_close_{name}"] * 100.0
        thr = DIR_THRESHOLDS.get(name, 0.0)
        merged[f"dir_{name}"] = (merged[f"target_pct_{name}"] > thr).astype(int)

    # Important: remove rows where any of the indicator columns are NaN due to windows
    # Find indicator columns (those we added start with '15m_', '1h_', '1d_')
    indicator_prefixes = ("15m_", "1h_", "1d_")
    indicator_cols = [c for c in merged.columns if c.startswith(indicator_prefixes)]
    print(f"ℹ️ Found {len(indicator_cols)} indicator columns. Dropping rows with NaNs in these (causal window).")
    before = len(merged)
    merged = merged.dropna(subset=indicator_cols).copy()

    # drop the trailing rows where future targets are NaN (due to shift)
    merged = merged.iloc[:-max_steps].reset_index(drop=True)

    after = len(merged)
    print(f"ℹ️ Dropped {before - after} rows (indicator NaNs + trailing horizon rows). Final shape: {merged.shape}")

    # Optionally add some volatility / regime features aggregated from indicators
    # e.g., ratio of ema8/ema21, normalized atr
    if "15m_ema8" in merged.columns and "15m_ema21" in merged.columns:
        merged["15m_ema8_div_21"] = merged["15m_ema8"] / (merged["15m_ema21"].replace(0, np.nan))
    if "15m_atr14" in merged.columns and "15m_close" in merged.columns:
        merged["15m_atr_to_price"] = merged["15m_atr14"] / merged["15m_close"]

    # Save combined file
    ok = _safe_parquet_write(merged, OUT_FILE)
    if ok:
        print(f"✅ Saved combined Phase-4 parquet → {OUT_FILE}")
    else:
        print(f"⚠️ parquet write failed — CSV fallback saved next to {OUT_FILE.with_suffix('.csv')}")

    # Now export separate datasets per horizon (subset of columns + label)
    print("ℹ️ Exporting per-horizon datasets...")
    for name, path in HORIZON_FILES.items():
        cols_to_keep = []

        # core: keep original anchor OHLCV (15m_*) and higher tf closes if present
        base_cols = [c for c in merged.columns if c.startswith("15m_")]
        cols_to_keep += base_cols

        # include aligned higher-tf indicator columns for the horizon (1h_*, 1d_*)
        if name in ("6h", "12h", "24h"):
            # longer horizons get 1h indicators if present and 1d if present
            cols_to_keep += [c for c in merged.columns if c.startswith("1h_")]
            cols_to_keep += [c for c in merged.columns if c.startswith("1d_")]
        elif name == "1h":
            cols_to_keep += [c for c in merged.columns if c.startswith("1h_")]
        else:  # 15m
            pass

        # include engineered features
        engineered = [c for c in merged.columns if c in ("15m_ema8_div_21", "15m_atr_to_price")]
        cols_to_keep += engineered

        # target and dir labels for this horizon
        cols_to_keep += [f"future_close_{name}", f"target_pct_{name}", f"dir_{name}", f"baseline_close_{name}"]

        # remove duplicates and ensure existence
        cols_to_keep = [c for c in dict.fromkeys(cols_to_keep) if c in merged.columns]

        df_h = merged[cols_to_keep].copy()
        # Drop rows with NaNs in the final subset if any remain
        df_h = df_h.dropna().reset_index(drop=True)

        ok = _safe_parquet_write(df_h, path)
        if ok:
            print(f"✅ Saved {name} dataset → {path} (shape {df_h.shape})")
        else:
            print(f"⚠️ parquet write failed for {path} — CSV fallback saved.")

    print("🎉 Phase-4 fixed generation complete.")

if __name__ == "__main__":
    create_phase4_fixed()
