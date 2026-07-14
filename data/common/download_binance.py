# data/download_binance.py
"""
Download multi-timeframe OHLCV data from Binance public klines.
Saves per-symbol files: datasets/raw/<SYMBOL>/<SYMBOL>_<TF>.csv

Retention:
 - 1m  -> 90 days
 - 15m -> 6 months
 - 1h  -> 1 year
 - 4h  -> 1 year
 - 1d  -> 1 year
"""
import os
from pathlib import Path
from time import sleep
from tqdm import tqdm
import pandas as pd
from binance.client import Client

client = Client()

SYMBOLS = ["BTCUSDT","ETHUSDT","BNBUSDT","XRPUSDT",
           "ADAUSDT","DOTUSDT","DOGEUSDT","SOLUSDT"]

TF_LOOKBACK = {
    "1m": "90 days ago UTC",
    "15m": "6 months ago UTC",
    "1h": "1 year ago UTC",
    "4h": "1 year ago UTC",
    "1d": "1 year ago UTC"
}
TF_ORDER = ["1m","15m","1h","4h","1d"]

RAW_DIR = Path("datasets/raw")
RAW_DIR.mkdir(parents=True, exist_ok=True)

def download_tf(symbol: str, tf: str, lookback: str):
    out_dir = RAW_DIR / symbol
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{symbol}_{tf}.csv"
    try:
        print(f"📥 Fetching {symbol} {tf} ...")
        klines = client.get_historical_klines(symbol, tf, lookback)
        if not klines:
            print(f"⚠️ No klines for {symbol} {tf}")
            return
        df = pd.DataFrame(klines, columns=[
            "open_time","open","high","low","close","volume",
            "close_time","quote_asset_volume","trades",
            "taker_base_vol","taker_quote_vol","ignore"
        ])
        df["timestamp"] = pd.to_datetime(df["open_time"], unit="ms")
        df = df[["timestamp","open","high","low","close","volume","trades"]]
        df[["open","high","low","close","volume"]] = df[["open","high","low","close","volume"]].astype(float)
        df.to_csv(out_file, index=False)
        print(f"✅ Saved {out_file} ({len(df)} rows)")
    except Exception as e:
        print(f"Error downloading {symbol} {tf}: {e}")

if __name__ == "__main__":
    for sym in tqdm(SYMBOLS):
        for tf in TF_ORDER:
            download_tf(sym, tf, TF_LOOKBACK[tf])
            sleep(0.8)
    print("✅ Download complete.")
