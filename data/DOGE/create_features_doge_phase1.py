"""
Create Phase-1 Feature Engineering dataset for DOGEUSDT only
"""

import os
from pathlib import Path
import pandas as pd
import numpy as np

RAW = Path("datasets/raw/DOGEUSDT")
OUT_DIR = Path("datasets/processed/DOGEUSDT/processed_phase1")
OUT_DIR.mkdir(parents=True, exist_ok=True)

FILES = {
    "1m": RAW / "DOGEUSDT_1m.csv",
    "15m": RAW / "DOGEUSDT_15m.csv",
    "1h": RAW / "DOGEUSDT_1h.csv",
    "4h": RAW / "DOGEUSDT_4h.csv",
    "1d": RAW / "DOGEUSDT_1d.csv",
}

def load_tf(label, file_path):
    df = pd.read_csv(file_path)

    # ✅ Fix timestamp column variations
    time_cols = ["open_time", "Open time", "open time", "timestamp", "t", "date", "Date"]
    real_col = None
    for c in time_cols:
        if c in df.columns:
            real_col = c
            break

    if real_col is None:
        raise ValueError(f"No time column found in {file_path}")

    df["open_time"] = pd.to_datetime(df[real_col])
    df = df.sort_values("open_time").set_index("open_time")

    # ✅ Rename columns with tf suffix
    rename = {c: f"{label}_{c}" for c in df.columns}
    df = df.rename(columns=rename)

    # ✅ Drop duplicated trades column if created
    dup_trades = f"{label}_trades"
    if dup_trades in df.columns:
        cols = df.columns.drop_duplicates()
        df = df[cols]

    return df

def create_phase1_dataset():
    print("\n🚀 Building Phase-1 dataset for DOGEUSDT...")

    merged = load_tf("15m", FILES["15m"])  # anchor

    for label, file in FILES.items():
        if label == "15m":
            continue
        df = load_tf(label, file)
        merged = merged.join(df, how="left")

    merged = merged.fillna(method="ffill").dropna()

    print(f"✅ Feature dataset shape: {merged.shape}")

    out_path = OUT_DIR / "DOGEUSDT_phase1.parquet"
    merged.to_parquet(out_path)

    print(f"✅ Saved: {out_path}")

if __name__ == "__main__":
    create_phase1_dataset()
