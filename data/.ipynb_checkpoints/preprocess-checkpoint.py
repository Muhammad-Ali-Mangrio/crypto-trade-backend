# preprocess.py
import os
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler
import joblib
from config import SYMBOLS, INTERVAL, LOOKBACK, HORIZONS, DATA_DIR, ARTIFACTS_DIR, BINANCE_BASE
import requests

# -----------------------------
# Fetch historical data from Binance
# -----------------------------
def fetch_klines(symbol, interval, limit=1000):
    url = f"{BINANCE_BASE}/api/v3/klines"
    params = {"symbol": symbol, "interval": interval, "limit": limit}
    r = requests.get(url, params=params)
    r.raise_for_status()
    data = r.json()
    df = pd.DataFrame(data, columns=[
        "open_time","open","high","low","close","volume",
        "close_time","qav","trades","tb_base","tb_quote","ignore"
    ])
    df["open"] = df["open"].astype(float)
    df["high"] = df["high"].astype(float)
    df["low"] = df["low"].astype(float)
    df["close"] = df["close"].astype(float)
    df["volume"] = df["volume"].astype(float)
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms")
    return df[["open_time","open","high","low","close","volume"]]

# -----------------------------
# Build dataset for one symbol
# -----------------------------
def build_dataset(symbol):
    print(f"Processing {symbol} ...")
    df = fetch_klines(symbol, INTERVAL, 1500)

    # Features
    feats = df[["open","high","low","close","volume"]].values

    # Scale
    scaler = MinMaxScaler()
    feats_scaled = scaler.fit_transform(feats)

    # Save scaler
    art = Path(ARTIFACTS_DIR) / symbol
    art.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, art / "scaler.pkl")

    X, y_reg, y_cls = [], [], []

    n_h = len(HORIZONS)

    # Build rolling sequences
    for i in range(LOOKBACK, len(df) - max(int(v) for v in HORIZONS.values())):
        seq_x = feats_scaled[i-LOOKBACK:i]
        seq_y_reg, seq_y_cls = [], []
        for h_name, h_val in HORIZONS.items():
            step = int(h_val)  # horizon in number of base candles
            future_close = df["close"].iloc[i+step]
            curr_close = df["close"].iloc[i]
            ret = (future_close - curr_close) / curr_close
            seq_y_reg.append([ret])
            seq_y_cls.append([1,0] if ret < 0 else [0,1])  # one-hot
        X.append(seq_x)
        y_reg.append(seq_y_reg)
        y_cls.append(seq_y_cls)

    X = np.array(X, dtype=np.float32)
    y_reg = np.array(y_reg, dtype=np.float32)
    y_cls = np.array(y_cls, dtype=np.float32)

    # Save all sequences for training
    np.save(art / "X.npy", X)
    np.save(art / "y_reg.npy", y_reg)
    np.save(art / "y_cls.npy", y_cls)

    # Save last sequence for inference
    X_last = X[-1:]
    np.save(art / "X_last.npy", X_last)

    print(f"{symbol}: X={X.shape}, y_reg={y_reg.shape}, y_cls={y_cls.shape}")

# -----------------------------
# Run preprocessing for all symbols
# -----------------------------
if __name__ == "__main__":
    Path(DATA_DIR).mkdir(exist_ok=True)
    Path(ARTIFACTS_DIR).mkdir(exist_ok=True)
    for sym in SYMBOLS:
        build_dataset(sym)
