# data/check_phase6.py
from pathlib import Path
import pandas as pd

P = Path("datasets/processed_phase6/BTCUSDT_phase6.parquet")
if not P.exists():
    print("Phase6 file not found:", P)
else:
    df = pd.read_parquet(P)
    print("✅ Dataset Loaded")
    print("Shape:", df.shape)
    print("\nColumns:")
    for c in df.columns:
        print(c)
    print("\nDir counts (per horizon):")
    for h in ["1h","6h","12h","24h"]:
        col = f"dir_{h}"
        print(h, df[col].value_counts(dropna=False).to_dict())
