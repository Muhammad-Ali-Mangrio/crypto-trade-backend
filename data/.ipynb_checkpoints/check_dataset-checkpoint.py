# data/check_dataset.py
import os
import pandas as pd
from config import Config


def check_dataset(symbol: str):
    """Check if dataset exists and print basic stats."""
    file_path = os.path.join(Config.DATA_DIR, f"{symbol}.csv")
    if not os.path.exists(file_path):
        print(f"❌ {symbol} dataset not found at {file_path}")
        return

    df = pd.read_csv(file_path)
    print(f"\n✅ {symbol} dataset loaded. Shape: {df.shape}")
    print(df.head(3))
    print(df.tail(3))
    print(f"Columns: {list(df.columns)}")
    print(f"Date range: {df['open_time'].iloc[0]} → {df['open_time'].iloc[-1]}")


def main():
    for symbol in Config.SYMBOLS:
        check_dataset(symbol)


if __name__ == "__main__":
    main()
