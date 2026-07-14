# data/check_phase1_features.py

from pathlib import Path
import pandas as pd

PHASE1 = Path("datasets/processed_phase1/BTCUSDT_phase1.parquet")

def main():
    if not PHASE1.exists():
        print(f"❌ File not found: {PHASE1}")
        print("➡ Run Phase-1 script first.")
        return
    
    print("✅ Loading Phase-1 dataset...\n")
    df = pd.read_parquet(PHASE1)
    cols = df.columns.tolist()

    def check(col_prefix):
        has = any(c.startswith(col_prefix) for c in cols)
        print(f"{'✅' if has else '❌'} {col_prefix}*", "found" if has else "NOT found")

    print("🔍 Checking important timeframes:\n")
    check("15m_")
    check("1h_")
    check("1d_")
    check("4h_")  # optional

    print("\n📌 Total columns:", len(cols))
    print("Example first 10 columns:", cols[:10])

if __name__ == "__main__":
    main()
