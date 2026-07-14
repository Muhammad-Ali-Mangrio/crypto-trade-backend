from pathlib import Path
import pandas as pd
from sklearn.preprocessing import StandardScaler
import joblib

DATA_PATH = Path("datasets/processed_phase6E/BTCUSDT_phase6E.parquet")
SCALER_PATH = Path("models/BTCUSDT_phase6E/scaler_and_cols.pkl")

def recreate_scaler():
    df = pd.read_parquet(DATA_PATH)

    # Drop timestamp columns
    drop_cols = [c for c in df.columns if "time" in c or "date" in c]
    df = df.drop(columns=drop_cols, errors="ignore")

    # Keep only numeric columns
    df = df.select_dtypes(include=["number"]).fillna(0)

    # Exclude targets and direction columns
    exclude = [c for c in df.columns if "target" in c or "dir" in c]
    feature_cols = [c for c in df.columns if c not in exclude]

    scaler = StandardScaler()
    scaler.fit(df[feature_cols])

    SCALER_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump((scaler, feature_cols), SCALER_PATH)

    print(f"✅ Recreated scaler_and_cols.pkl with {len(feature_cols)} features")

if __name__ == "__main__":
    recreate_scaler()
