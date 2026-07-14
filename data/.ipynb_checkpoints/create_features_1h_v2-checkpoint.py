"""
create_features_1h_v2.py
Generates technical indicators and targets for 1-hour BTCUSDT data
and saves them to datasets/processed_1h/BTCUSDT_1h_features.csv
"""

import pandas as pd
import numpy as np
from pathlib import Path

def build_features():
    input_path = Path("datasets/processed_1h/BTCUSDT_1h_merged.csv")
    output_path = Path("datasets/processed_1h/BTCUSDT_1h_features.csv")

    print(f"📥 Loading {input_path}")
    df = pd.read_csv(input_path)

    # Ensure timestamp is datetime
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    # Sort chronologically
    df = df.sort_values("timestamp").reset_index(drop=True)

    # --- Handle missing fundingRate ---
    if "fundingRate" in df.columns:
        df["fundingRate"].fillna(0, inplace=True)

    # --- Technical Indicators ---
    df["ema_8"] = df["close"].ewm(span=8, adjust=False).mean()
    df["ema_21"] = df["close"].ewm(span=21, adjust=False).mean()
    delta = df["close"].diff()

    gain = np.where(delta > 0, delta, 0)
    loss = np.where(delta < 0, -delta, 0)
    avg_gain = pd.Series(gain).rolling(14).mean()
    avg_loss = pd.Series(loss).rolling(14).mean()
    rs = avg_gain / (avg_loss + 1e-9)
    df["rsi_14"] = 100 - (100 / (1 + rs))

    df["atr_14"] = (
        pd.concat([
            (df["high"] - df["low"]),
            (df["high"] - df["close"].shift()),
            (df["low"] - df["close"].shift())
        ], axis=1).abs().max(axis=1)
    ).rolling(14).mean()

    # MACD
    ema12 = df["close"].ewm(span=12, adjust=False).mean()
    ema26 = df["close"].ewm(span=26, adjust=False).mean()
    df["macd"] = ema12 - ema26
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_diff"] = df["macd"] - df["macd_signal"]

    # OBV (On-Balance Volume)
    df["obv"] = (np.sign(df["close"].diff()) * df["volume"]).fillna(0).cumsum()

    # Volume Rate of Change
    df["vol_roc_5"] = df["volume"].pct_change(5)

    # EMA crossover
    df["ema8_gt_21"] = (df["ema_8"] > df["ema_21"]).astype(int)

    # --- Targets ---
    df["target_close_1h"] = df["close"].shift(-1)
    df["target_pct_1h"] = (df["target_close_1h"] - df["close"]) / df["close"]
    df["dir_1h"] = (df["target_pct_1h"] > 0).astype(int)

    # Drop NaNs at the start (due to indicators)
    df.dropna(inplace=True)

    # Save processed file
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f"✅ Saved features → {output_path}")
    print(f"📊 Final shape: {df.shape}")
    print(f"📈 Columns: {list(df.columns)}")

if __name__ == "__main__":
    build_features()
