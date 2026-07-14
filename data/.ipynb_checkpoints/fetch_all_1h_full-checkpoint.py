"""
fetch_all_1h_full.py
Fetches 1-hour BTCUSDT OHLCV, funding rate, and open interest data from Binance,
merges them, and triggers feature creation.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from binance.client import Client
from datetime import datetime, timedelta
from time import sleep
from data.create_features_1h_v2 import build_features

# --- Configuration ---
SYMBOL = "BTCUSDT"
INTERVAL = Client.KLINE_INTERVAL_1HOUR
OUT_DIR = Path("datasets/processed_1h")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_FILE = OUT_DIR / f"{SYMBOL}_1h_merged.csv"

def fetch_ohlcv(limit=18000):
    client = Client()
    klines = client.get_historical_klines(SYMBOL, INTERVAL, "750 days ago UTC")
    data = []
    for k in klines:
        data.append([
            datetime.utcfromtimestamp(k[0] / 1000),
            float(k[1]), float(k[2]), float(k[3]), float(k[4]),
            float(k[5]), int(k[8])
        ])
    df = pd.DataFrame(data, columns=["timestamp", "open", "high", "low", "close", "volume", "trades"])
    print(f"✅ OHLCV fetched: {len(df)} rows")
    return df

def fetch_funding():
    # Binance doesn't have spot funding rate, so simulate or skip if unavailable
    try:
        client = Client()
        data = client.futures_funding_rate(symbol=SYMBOL, limit=1000)
        df = pd.DataFrame(data)
        df["fundingTime"] = pd.to_datetime(df["fundingTime"], unit="ms")
        df.rename(columns={"fundingTime": "timestamp"}, inplace=True)
        df = df[["timestamp", "fundingRate"]]
        print(f"✅ Funding fetched: {len(df)} rows")
        return df
    except Exception as e:
        print(f"⚠️ Funding fetch failed: {e}")
        return pd.DataFrame(columns=["timestamp", "fundingRate"])

def fetch_open_interest():
    try:
        client = Client()
        oi_data = client.futures_open_interest_hist(symbol=SYMBOL, period="1h", limit=500)
        df = pd.DataFrame(oi_data)
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
        df["openInterest"] = df["sumOpenInterest"].astype(float)
        df = df[["timestamp", "openInterest"]]
        print(f"✅ Open interest fetched: {len(df)} rows")
        return df
    except Exception as e:
        print(f"⚠️ Open interest fetch failed: {e}")
        return pd.DataFrame(columns=["timestamp", "openInterest"])

def merge_all():
    ohlcv = fetch_ohlcv()
    funding = fetch_funding()
    oi = fetch_open_interest()

    df = ohlcv.merge(funding, on="timestamp", how="left")
    df = df.merge(oi, on="timestamp", how="left")

    df.fillna(method="ffill", inplace=True)
    df.fillna(method="bfill", inplace=True)

    df.to_csv(OUT_FILE, index=False)
    print(f"✅ Merged dataset saved: {OUT_FILE}")
    return df


if __name__ == "__main__":
    df = merge_all()
    # ✅ Run feature creation (no argument)
    build_features()
