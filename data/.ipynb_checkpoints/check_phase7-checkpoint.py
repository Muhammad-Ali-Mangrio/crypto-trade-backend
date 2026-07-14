# data/check_phase7.py
from pathlib import Path
import pandas as pd

P = Path("datasets/processed_phase7/BTCUSDT_phase7.parquet")
if not P.exists():
    print("Phase7 file not found:", P)
else:
    df = pd.read_parquet(P)
    print("✅ Phase7 dataset loaded:", P)
    print("Shape:", df.shape)
    print("\nColumns:")
    for c in df.columns:
        print(c)
    print("\nValue counts per horizon (3-class 0/1/2):")
    for h in ["1h","6h","12h","24h"]:
        col = f"dir3_{h}"
        print(h, df[col].value_counts(dropna=False).to_dict())
