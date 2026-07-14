"""
Option-C-SINGLE Feature Builder for SOL (1h horizon only)
Outputs:
    datasets/processed/SOLUSDT/processed_phase7S_single/SOLUSDT_phase7S_single.parquet
"""

from pathlib import Path
import numpy as np
import pandas as pd
import ta

OUT_DIR = Path("datasets/processed/SOLUSDT/processed_phase7S_single")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_FILE = OUT_DIR / "SOLUSDT_phase7S_single.parquet"

SRC_LIST = [
    Path("datasets/processed/SOLUSDT/processed_phase6E/SOLUSDT_phase6E.parquet"),
    Path("datasets/processed/SOLUSDT/processed_phase4/SOLUSDT_phase4.parquet")
]


def find_source():
    for s in SRC_LIST:
        if s.exists():
            print("Using source:", s)
            return s
    raise FileNotFoundError("SOL phase6E or phase4 parquet not found")


def safe_entropy(x):
    if len(x) < 5:
        return 0.0
    hist, _ = np.histogram(x, bins=8, density=True)
    hist = hist[hist > 0]
    return -np.sum(hist * np.log(hist + 1e-9))


def build_features(df):
    df = df.copy()

    # --- anchor close/volume for SOL ---
    # expecting columns like: "15m_close", "15m_high", "15m_low", "15m_volume"
    close = df["15m_close"]
    high = df["15m_high"]
    low = df["15m_low"]
    vol = df["15m_volume"]

    # returns
    df["ret_1"] = close.pct_change(1).fillna(0)
    df["ret_4"] = close.pct_change(4).fillna(0)
    df["ret_8"] = close.pct_change(8).fillna(0)

    # entropy & rolling stats
    df["entropy_16"] = df["ret_1"].rolling(16).apply(safe_entropy).fillna(0)
    df["std_16"] = df["ret_1"].rolling(16).std().fillna(0)
    df["std_64"] = df["ret_1"].rolling(64).std().fillna(0)

    # MACD / RSI
    df["macd"] = ta.trend.macd(close).fillna(0)
    df["macd_signal"] = ta.trend.macd_signal(close).fillna(0)
    df["macd_hist"] = df["macd"] - df["macd_signal"]

    df["rsi14"] = ta.momentum.rsi(close).fillna(0)

    # VWAP ratio
    tp = (high + low + close) / 3
    df["vwap"] = (
        (tp * vol).rolling(16).sum() /
        (vol.rolling(16).sum() + 1e-9)
    ).fillna(0)
    df["vwap_ratio"] = df["vwap"] / (close + 1e-9)

    # volume z-score
    df["vol_z"] = (vol - vol.rolling(16).mean()) / (vol.rolling(16).std() + 1e-9)
    df["vol_z"] = df["vol_z"].fillna(0)

    # build ONLY 1h target (assuming 15m bars -> 4 steps = 1h)
    df["target_1h"] = close.shift(-4)
    df["target_pct_1h"] = (df["target_1h"] - close) / (close + 1e-9) * 100
    df["dir_1h"] = (df["target_pct_1h"] > 0).astype(int)

    # drop future rows used for target
    df = df.iloc[:-4].copy()

    # final non-null clean
    df.fillna(0, inplace=True)
    df = df.reset_index(drop=True)
    return df


def main():
    src = find_source()
    df = pd.read_parquet(src)
    out = build_features(df)
    out.to_parquet(OUT_FILE)
    print("Saved:", OUT_FILE)


if __name__ == "__main__":
    main()
