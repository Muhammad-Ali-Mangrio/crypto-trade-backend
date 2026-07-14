"""
Phase-7S Feature Creation (Single File Version)
BNB — Multi-TF Merge + Indicators + 1h fractional target
"""

import pandas as pd
import numpy as np
from pathlib import Path

SYMBOL = "BNBUSDT"
RAW_DIR = Path(f"datasets/raw/{SYMBOL}")
OUT_DIR = Path(f"datasets/processed/{SYMBOL}/processed_phase7S_single")
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# HELPERS
# ============================================================

def load_tf(tf: str):
    """Load timeframe CSV and rename columns with TF suffix."""
    path = RAW_DIR / f"{SYMBOL}_{tf}.csv"
    print(f"Loading {path} ...")

    df = pd.read_csv(path, parse_dates=["timestamp"])

    rename_map = {
        "open": f"{tf}_open",
        "high": f"{tf}_high",
        "low": f"{tf}_low",
        "close": f"{tf}_close",
        "volume": f"{tf}_volume",
        "trades": f"{tf}_trades",
    }

    df = df.rename(columns=rename_map)
    return df


def merge_on_timestamp(dfs):
    """Successively merge all TF DF on timestamp."""
    base = dfs[0]
    for df in dfs[1:]:
        base = pd.merge(base, df, on="timestamp", how="inner")
    return base


def add_indicators(df):
    """Calculate Indicators for required TFs."""

    # ----------------------- 1h indicators -----------------------
    df["1h_ema8"] = df["1h_close"].ewm(span=8).mean()
    df["1h_ema21"] = df["1h_close"].ewm(span=21).mean()

    df["1h_macd"] = df["1h_close"].ewm(span=12).mean() - df["1h_close"].ewm(span=26).mean()
    df["1h_macd_signal"] = df["1h_macd"].ewm(span=9).mean()
    df["1h_macd_hist"] = df["1h_macd"] - df["1h_macd_signal"]

    df["1h_rsi14"] = compute_rsi(df["1h_close"], 14)
    df["1h_atr14"] = compute_atr(df["1h_high"], df["1h_low"], df["1h_close"], 14)

    return df


def compute_rsi(series, period=14):
    delta = series.diff()
    up = delta.clip(lower=0)
    down = -1 * delta.clip(upper=0)

    ma_up = up.rolling(period).mean()
    ma_down = down.rolling(period).mean()

    return 100 - (100 / (1 + (ma_up / ma_down)))


def compute_atr(high, low, close, period=14):
    hl = high - low
    hc = (high - close.shift()).abs()
    lc = (low - close.shift()).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    return tr.rolling(period).mean()


# ============================================================
# MAIN
# ============================================================

def main():

    print("Loading RAW CSV files...")

    df_1m = load_tf("1m")
    df_15m = load_tf("15m")
    df_1h = load_tf("1h")
    df_4h = load_tf("4h")
    df_1d = load_tf("1d")

    print("Merging multi-TF data...")
    df = merge_on_timestamp([df_1m, df_15m, df_1h, df_4h, df_1d])

    print("Adding indicators...")
    df = add_indicators(df)

    # ========================================================
    # TARGETS
    # ========================================================

    print("Adding 1h fractional target...")

    df["target_frac_1h"] = df["1h_close"].pct_change(periods=1).shift(-1)

    # Clean NA
    df = df.dropna().reset_index(drop=True)

    # ========================================================
    # SAVE
    # ========================================================

    out_file = OUT_DIR / f"{SYMBOL}_phase7S_features.parquet"
    df.to_parquet(out_file)

    print(f"\nSaved Phase-7S dataset to:\n{out_file}")
    print("\nDONE.")


if __name__ == "__main__":
    main()
