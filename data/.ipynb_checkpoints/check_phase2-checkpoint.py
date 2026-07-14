import pandas as pd

df = pd.read_parquet("datasets/processed_phase1/BTCUSDT_phase1.parquet")

print("✅ Dataset Loaded")
print("Shape:", df.shape)
print("\nColumns:")
for col in df.columns:
    print(col)
