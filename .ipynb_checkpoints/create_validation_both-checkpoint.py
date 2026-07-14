"""
create_validation_all.py

Generates validation datasets for:

✔ Phase-7S (1-hour single-horizon transformer model)
✔ Phase-6E (multi-horizon GRU model: 1h, 6h, 12h, 24h)

Creates both:
A) training_split/    (same as trainer 85/15 split)
B) forward_test/      (latest unseen data window)

Output folders:
datasets/validation/<COIN>/phase7S/{training_split, forward_test}
datasets/validation/<COIN>/phase6E/{training_split, forward_test}
"""

import numpy as np
import pandas as pd
from pathlib import Path
import joblib
import warnings

warnings.filterwarnings("ignore")

COINS = [
    "BTCUSDT","ETHUSDT","BNBUSDT","ADAUSDT",
    "XRPUSDT","DOGEUSDT","SOLUSDT","DOTUSDT"
]

BASE_PROCESSED = Path("datasets/processed")
BASE_MODELS = Path("models")
BASE_SAVE = Path("datasets/validation")

# Default fallback seq_len if scaler file missing
SEQ_7S = 32
SEQ_6E = 64

HORIZONS_6E = ["1h","6h","12h","24h"]

FORWARD_WINDOW_7S = 5000
FORWARD_WINDOW_6E = 5000


# -----------------------------------------------------------
# LOAD SCALER + FEATURE COLS FROM TRAINED MODEL
# -----------------------------------------------------------
def load_scaler_pack(model_dir: Path):
    pkl = model_dir / "scaler_and_cols.pkl"
    if not pkl.exists():
        return None, None, None
    data = joblib.load(pkl)
    return data.get("scaler"), data.get("feature_cols"), data.get("seq_len")


# -----------------------------------------------------------
# BUILD SEQUENCES
# -----------------------------------------------------------
def build_sequences(arr, seq_len):
    X = []
    for i in range(len(arr) - seq_len):
        X.append(arr[i:i+seq_len])
    return np.array(X)


# -----------------------------------------------------------
# PROCESS PHASE-7S
# -----------------------------------------------------------
def generate_phase7S(coin):
    print(f"   → Phase-7S for {coin}")

    proc_dir = BASE_PROCESSED / coin / "processed_phase7S_single"
    parquet_files = list(proc_dir.glob("*.parquet"))
    if not parquet_files:
        print("     ❌ No Phase-7S parquet found — skipping")
        return
    
    df = pd.read_parquet(parquet_files[0])

    # Load scaler
    mdir = BASE_MODELS / coin
    model_folders = list(mdir.glob("*phase7S*"))
    scaler = None
    cols = None
    seq_len = None

    for f in model_folders:
        s, c, sl = load_scaler_pack(f)
        if s is not None:
            scaler, cols, seq_len = s, c, sl
            break

    if seq_len is None:
        seq_len = SEQ_7S

    if cols is None:
        # auto detect numeric excluding target
        cols = [c for c in df.columns if df[c].dtype != "object" and c not in ["dir_1h", "target_pct_1h"]]

    feats = df[cols].astype("float32").values
    feats_scaled = scaler.transform(feats) if scaler is not None else feats

    # Build X
    X = build_sequences(feats_scaled, seq_len)

    # Build Y
    if "dir_1h" in df.columns:
        y = np.array([df["dir_1h"].iat[i+seq_len] for i in range(len(df)-seq_len)])
    else:
        y = np.array([(1 if df["target_pct_1h"].iat[i+seq_len] > 0 else 0)
                      for i in range(len(df)-seq_len)])

    # Split for training-style validation
    n = len(X)
    split = int(n * 0.85)

    saveA = BASE_SAVE / coin / "phase7S" / "training_split"
    saveA.mkdir(parents=True, exist_ok=True)

    np.save(saveA / "X_val.npy", X[split:])
    np.save(saveA / "y_val.npy", y[split:])

    print(f"     ✓ training_split: X={X[split:].shape}, y={y[split:].shape}")

    # Forward-test validation
    df2 = feats_scaled[-(FORWARD_WINDOW_7S + seq_len):]
    X2 = build_sequences(df2, seq_len)
    y2 = y[-len(X2):]

    saveB = BASE_SAVE / coin / "phase7S" / "forward_test"
    saveB.mkdir(parents=True, exist_ok=True)

    np.save(saveB / "X_val.npy", X2)
    np.save(saveB / "y_val.npy", y2)

    print(f"     ✓ forward_test:  X={X2.shape}, y={y2.shape}")


# -----------------------------------------------------------
# PROCESS PHASE-6E
# -----------------------------------------------------------
def generate_phase6E(coin):
    print(f"   → Phase-6E for {coin}")

    proc_dir = BASE_PROCESSED / coin / "processed_phase4"
    files = list(proc_dir.glob("*.parquet"))
    if not files:
        print("     ❌ No Phase-6E parquet found")
        return
    df = pd.read_parquet(files[0])

    # Load scaler
    model_dir = BASE_MODELS / coin / f"{coin}_phase6E"
    scaler, cols, seq_len = load_scaler_pack(model_dir)

    if seq_len is None:
        seq_len = SEQ_6E

    # Targets
    yreg_cols = [f"target_pct_{h}" for h in HORIZONS_6E]
    ycls_cols = [f"dir_{h}" for h in HORIZONS_6E]

    feats = df[cols].astype("float32").values
    feats_scaled = scaler.transform(feats)

    yreg = df[yreg_cols].values.astype("float32")
    ycls = df[ycls_cols].values.astype("float32")

    X = build_sequences(feats_scaled, seq_len)
    yreg_seq = yreg[seq_len:]
    ycls_seq = ycls[seq_len:]

    # Training-split
    n = len(X)
    split = int(n * 0.85)

    saveA = BASE_SAVE / coin / "phase6E" / "training_split"
    saveA.mkdir(parents=True, exist_ok=True)

    np.save(saveA / "X_val.npy", X[split:])
    np.save(saveA / "y_reg.npy", yreg_seq[split:])
    np.save(saveA / "y_cls.npy", ycls_seq[split:])

    print(f"     ✓ training_split: X={X[split:].shape}")

    # Forward-test
    df2 = feats_scaled[-(FORWARD_WINDOW_6E + seq_len):]
    X2 = build_sequences(df2, seq_len)

    yreg2 = yreg[-len(X2):]
    ycls2 = ycls[-len(X2):]

    saveB = BASE_SAVE / coin / "phase6E" / "forward_test"
    saveB.mkdir(parents=True, exist_ok=True)

    np.save(saveB / "X_val.npy", X2)
    np.save(saveB / "y_reg.npy", yreg2)
    np.save(saveB / "y_cls.npy", ycls2)

    print(f"     ✓ forward_test:  X={X2.shape}")


# -----------------------------------------------------------
# MAIN
# -----------------------------------------------------------
if __name__ == "__main__":
    print("\n===================================")
    print("   CREATE VALIDATION SETS (7S & 6E)")
    print("===================================\n")

    for coin in COINS:
        print(f"\n=== {coin} ===")
        generate_phase7S(coin)
        generate_phase6E(coin)

    print("\n✔ ALL DONE — VALIDATION SETS READY!")
