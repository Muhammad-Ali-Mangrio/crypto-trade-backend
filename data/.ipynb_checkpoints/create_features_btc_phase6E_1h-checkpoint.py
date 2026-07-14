# data/create_features_btc_phase6E_1h.py
"""
Phase-6E_1h feature builder
Focuses on short-term predictive signals for 1-hour horizon
Input: datasets/processed_phase4/BTCUSDT_phase4.parquet
Output: datasets/processed_phase6E_1h/BTCUSDT_phase6E_1h.parquet
"""

from pathlib import Path
import pandas as pd
import numpy as np

# -------------------------------
# Helper indicators
# -------------------------------
def ema(series, span):
    return series.ewm(span=span, adjust=False).mean()

def rsi(series, window=14):
    delta = series.diff()
    gain = np.where(delta > 0, delta, 0)
    loss = np.where(delta < 0, -delta, 0)
    avg_gain = pd.Series(gain).rolling(window=window).mean()
    avg_loss = pd.Series(loss).rolling(window=window).mean()
    rs = avg_gain / (avg_loss + 1e-9)
    return 100 - (100 / (1 + rs))

def macd(series, fast=12, slow=26, signal=9):
    ema_fast = ema(series, fast)
    ema_slow = ema(series, slow)
    macd_line = ema_fast - ema_slow
    signal_line = ema(macd_line, signal)
    hist = macd_line - signal_line
    return macd_line, signal_line, hist

# -------------------------------
# Main build logic
# -------------------------------
def build_phase6E_1h():
    src = Path("datasets/processed_phase4/BTCUSDT_phase4.parquet")
    out_dir = Path("datasets/processed_phase6E_1h")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"📂 Loading {src.name} ...")
    df = pd.read_parquet(src)
    print(f"✅ Loaded shape: {df.shape}")

    # Use only 1h timeframe columns
    base_cols = [c for c in df.columns if c.startswith("1h_")]
    df = df[base_cols].copy()
    df = df.rename(columns=lambda x: x.replace("1h_", ""))

    # --------------------------------------
    # Technical Indicators
    # --------------------------------------
    df["return_1h"] = df["close"].pct_change()
    df["vol_chg"] = df["volume"].pct_change()
    df["hl_range"] = (df["high"] - df["low"]) / df["close"]
    df["oc_change"] = (df["close"] - df["open"]) / df["open"]

    # EMAs
    for span in [5, 10, 20, 50]:
        df[f"ema_{span}"] = ema(df["close"], span)

    # RSI
    df["rsi_14"] = rsi(df["close"], 14)
    df["rsi_7"] = rsi(df["close"], 7)

    # MACD
    macd_line, signal_line, hist = macd(df["close"])
    df["macd_line"], df["macd_signal"], df["macd_hist"] = macd_line, signal_line, hist

    # Lag features
    for lag in [1, 2, 3, 6]:
        df[f"close_lag_{lag}"] = df["close"].shift(lag)
        df[f"return_lag_{lag}"] = df["return_1h"].shift(lag)

    # Rolling volatility & mean reversion
    for win in [3, 6, 12]:
        df[f"volatility_{win}"] = df["return_1h"].rolling(win).std()
        df[f"rolling_mean_{win}"] = df["close"].rolling(win).mean()
        df[f"price_dist_{win}"] = df["close"] / (df[f"rolling_mean_{win}"] + 1e-9)

    # Drop NaN and reset index
    df = df.dropna().reset_index(drop=True)

    # --------------------------------------
    # Targets
    # --------------------------------------
    df["future_close"] = df["close"].shift(-1)
    df["pct_change_1h"] = (df["future_close"] - df["close"]) / df["close"]
    df["direction_1h"] = (df["pct_change_1h"] > 0).astype(int)

    # Clean
    df = df.dropna().reset_index(drop=True)

    # --------------------------------------
    # Save
    # --------------------------------------
    out_path = out_dir / "BTCUSDT_phase6E_1h.parquet"
    df.to_parquet(out_path)
    print(f"✅ Saved specialized 1h dataset → {out_path}")
    print(f"📊 Final shape: {df.shape}")
    print(f"📈 Example columns: {df.columns[:10].tolist()}")

if __name__ == "__main__":
    build_phase6E_1h()
