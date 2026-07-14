# data/create_features_btc_phase7_conf.py
"""
Generate Phase-7 dataset by running Stage-1 model over your base dataset
and adding `conf_1h` (probability of UP) column aligned with sequence end.
Saves: datasets/processed_phase7/BTCUSDT_phase7.parquet
"""
import os, traceback
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf

SYMBOL = "BTCUSDT"
STAGE1_DIR = Path(f"models/{SYMBOL}_phase7_stage1")
OUT_DIR = Path("datasets/processed_phase7")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_FILE = OUT_DIR / f"{SYMBOL}_phase7.parquet"

# Candidate input datasets (phase6E preferred)
CANDIDATES = [
    Path("datasets/processed_phase6E") / f"{SYMBOL}_phase6E.parquet",
    Path("datasets/processed_phase6C") / f"{SYMBOL}_phase6C.parquet",
    Path("datasets/processed_phase5") / f"{SYMBOL}_phase5.parquet",
    Path("datasets/processed_phase4") / f"{SYMBOL}_phase4.parquet",
]

def find_input():
    for p in CANDIDATES:
        if p.exists():
            return p
    raise FileNotFoundError("No input dataset found. Run earlier phases (phase4/5/6).")

def load_stage1():
    mdl = STAGE1_DIR / "best_model.h5"
    meta = STAGE1_DIR / "scaler_and_cols.pkl"
    if not mdl.exists() or not meta.exists():
        raise FileNotFoundError("Stage-1 model or meta missing. Run lstm_train_btc_phase7_stage1 first.")
    model = tf.keras.models.load_model(str(mdl))
    metad = joblib.load(meta)
    return model, metad

def create_conf_column():
    in_path = find_input()
    print("Loading dataset:", in_path)
    df = pd.read_parquet(in_path)
    model, meta = load_stage1()

    seq_len = int(meta.get("seq_len", 32))
    feature_cols = meta["feature_cols"]
    scaler = meta["scaler"]

    # prepare feature array (drop timestamps)
    tscols = [c for c in df.columns if "timestamp" in c.lower() or "open_time" in c.lower() or c.lower()=="date"]
    df_feat = df.drop(columns=tscols, errors="ignore").copy()

    # Ensure all required feature_cols are present
    missing = [c for c in feature_cols if c not in df_feat.columns]
    if missing:
        raise RuntimeError("Missing feature columns needed by Stage-1: " + ", ".join(missing))

    X_all = df_feat[feature_cols].astype(float).values
    X_scaled = scaler.transform(X_all).astype(np.float32)
    n = len(X_scaled)
    conf = np.full((n,), np.nan, dtype=np.float32)

    # sliding windows -> predict and set at window end index
    print("Generating rolling predictions (this may take a few moments)...")
    batch = 256
    # form windows indexes
    idxs = list(range(0, n - seq_len + 1))
    # iterate in batches to avoid memory spikes
    for start in range(0, len(idxs), batch):
        batch_idxs = idxs[start:start+batch]
        Xbatch = np.stack([X_scaled[i:i+seq_len] for i in batch_idxs], axis=0)
        preds = model.predict(Xbatch, verbose=0)
        probs = preds[1].flatten()   # classification prob for UP
        # assign to conf at index i+seq_len-1 ? earlier code used i+seq_len (target at seq_end index)
        # We matched training earlier: y at i+seq_len. So assign to index i+seq_len
        for j, i in enumerate(batch_idxs):
            target_idx = i + seq_len
            if target_idx < n:
                conf[target_idx] = float(probs[j])

    # append conf column (align to dataframe)
    df_out = df.copy()
    df_out["conf_1h"] = conf

    # drop rows at head/tail with NaN in conf or targets to keep training-safe set
    # preserve full file but warn about NaNs
    n_missing = df_out["conf_1h"].isna().sum()
    print(f"conf_1h created — NaN entries: {n_missing} / {len(df_out)}")

    # Save parquet
    df_out.to_parquet(OUT_FILE)
    print("Saved Phase-7 dataset:", OUT_FILE)


if __name__ == "__main__":
    try:
        create_conf_column()
    except Exception:
        traceback.print_exc()
        raise
