# data/dataset.py
"""
Create processed multi-timeframe datasets aligned to 15m anchor.
Saves:
 - datasets/processed/<SYMBOL>_multi.parquet
 - datasets/processed/<SYMBOL>_multi.csv (chunked)
 - datasets/processed/<SYMBOL>_sample.csv (first 2000 rows)
"""
import os
from pathlib import Path
import pandas as pd
import numpy as np
import ta
from tqdm import tqdm

RAW = Path("datasets/raw")
OUT = Path("datasets/processed")
OUT.mkdir(parents=True, exist_ok=True)

SYMBOLS = ["BTCUSDT","ETHUSDT","BNBUSDT","XRPUSDT",
           "ADAUSDT","DOTUSDT","DOGEUSDT","SOLUSDT"]

TF_LIST = ["1m","15m","1h","4h","1d"]
ANCHOR_TF = "15m"
HOURS_LOOKBACK = 72  # used by model
STEPS_PER_HOUR = 4
SEQ_LEN = HOURS_LOOKBACK * STEPS_PER_HOUR  # 288

HORIZONS = {
    "15m": 1,
    "1h": 4,
    "6h": 24,
    "12h": 48,
    "24h": 96
}

def find_file(symbol: str, tf: str):
    folder = RAW / symbol
    candidates = [
        folder / f"{symbol}_{tf}.csv",
        folder / f"{tf}.csv",
        folder / f"{symbol}-{tf}.csv"
    ]
    for p in candidates:
        if p.exists():
            return p
    return None

def load_tf(symbol: str, tf: str):
    p = find_file(symbol, tf)
    if p is None:
        return None
    df = pd.read_csv(p)
    df.columns = [c.lower() for c in df.columns]
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    elif "open_time" in df.columns:
        df["timestamp"] = pd.to_datetime(df["open_time"], unit="ms", errors="coerce")
    else:
        try:
            df["timestamp"] = pd.to_datetime(df.iloc[:,0], errors="coerce")
        except Exception:
            df["timestamp"] = pd.NaT
    for col in ["open","high","low","close","volume"]:
        if col not in df.columns:
            df[col] = np.nan
    df = df[["timestamp","open","high","low","close","volume"]].dropna(subset=["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df

def add_ta(df: pd.DataFrame, prefix: str):
    if df is None or df.empty:
        return df
    out = df.copy()
    try:
        s = out["close"]
        out[f"{prefix}_ema20"] = s.ewm(span=20).mean()
        out[f"{prefix}_ema50"] = s.ewm(span=50).mean()
        out[f"{prefix}_rsi"] = (s - s.shift(14)) / (s.shift(14) + 1e-9)
        out[f"{prefix}_ret1"] = s.pct_change()
        out[f"{prefix}_vol"] = out["volume"]
    except Exception as e:
        print(f"TA error {prefix}: {e}")
    out = out.rename(columns={
        "open": f"{prefix}_open",
        "high": f"{prefix}_high",
        "low": f"{prefix}_low",
        "close": f"{prefix}_close",
        "volume": f"{prefix}_volume",
    })
    return out

def build_symbol(symbol: str):
    print(f"\n⚙️ Processing {symbol} ...")
    anchor = load_tf(symbol, ANCHOR_TF)
    if anchor is None or anchor.empty:
        print(f"❌ Missing anchor {ANCHOR_TF} for {symbol}")
        return
    anchor_ta = add_ta(anchor, ANCHOR_TF).dropna().reset_index(drop=True)
    merged = anchor_ta.copy()
    for tf in TF_LIST:
        if tf == ANCHOR_TF:
            continue
        df = load_tf(symbol, tf)
        if df is None or df.empty:
            print(f"⚠️ Missing {tf} for {symbol}, skipping.")
            continue
        tf_ta = add_ta(df, tf).dropna().reset_index(drop=True)
        try:
            merged = pd.merge_asof(
                merged.sort_values("timestamp"),
                tf_ta.sort_values("timestamp"),
                on="timestamp",
                direction="backward",
                tolerance=pd.Timedelta("2h")
            )
        except Exception as e:
            print(f"Merge error {symbol} {tf}: {e}")
    merged = merged.sort_values("timestamp").ffill().bfill().dropna()
    if merged.empty:
        print(f"❌ Merged dataset empty for {symbol}")
        return
    df = merged.copy()
    for name, steps in HORIZONS.items():
        df[f"target_{name}"] = df[f"{ANCHOR_TF}_close"].shift(-steps)
    df.dropna(inplace=True)
    if df.empty:
        print(f"❌ No rows after creating targets for {symbol}")
        return
    out_parquet = OUT / f"{symbol}_multi.parquet"
    out_csv = OUT / f"{symbol}_multi.csv"
    out_sample = OUT / f"{symbol}_sample.csv"
    try:
        df.to_parquet(out_parquet, index=False)
        print(f"✅ Parquet saved → {out_parquet} ({df.shape[0]}×{df.shape[1]})")
    except Exception as e:
        print(f"Parquet save failed: {e}")
    try:
        chunk = 100_000
        header_written = False
        with open(out_csv, "w", encoding="utf-8", newline="") as f:
            for i in range(0, len(df), chunk):
                chunk_df = df.iloc[i:i+chunk]
                chunk_df.to_csv(f, header=(not header_written), index=False, mode="a")
                header_written = True
        print(f"✅ CSV saved → {out_csv}")
    except Exception as e:
        print(f"CSV save failed: {e}")
    df.head(2000).to_csv(out_sample, index=False)
    print(f"📄 Sample saved → {out_sample}")

def main():
    for s in tqdm(SYMBOLS):
        build_symbol(s)
    print("\n✅ All symbols processed.")

if __name__ == "__main__":
    main()
