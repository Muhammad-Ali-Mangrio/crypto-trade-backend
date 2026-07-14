# data/lstm_infer_btc_phase6D.py
"""
Inference script for Phase-6D.
Loads:
 - models/BTCUSDT_phase6D/best_model.h5
 - models/BTCUSDT_phase6D/scaler_and_cols.pkl
Uses Binance public client to fetch current price (BTCUSDT).
Prints estimated price for horizons and classification/confidence plus training report excerpt.
"""
from pathlib import Path
import joblib
import pandas as pd
import numpy as np
import tensorflow as tf
from binance.client import Client
from datetime import datetime

MODEL_DIR = Path("models/BTCUSDT_phase6D")
DATA_FILE_CANDIDATES = [
    Path("datasets/processed_phase6C/BTCUSDT_phase6C.parquet"),
    Path("datasets/processed_phase4/BTCUSDT_phase4.parquet"),
]
HORIZONS = ["1h", "6h", "12h", "24h"]

def load_model_and_meta():
    mdl = MODEL_DIR / "best_model.h5"
    meta = MODEL_DIR / "scaler_and_cols.pkl"
    if not mdl.exists() or not meta.exists():
        raise FileNotFoundError("Model or meta not found. Run training (lstm_train_btc_phase6D) first.")
    model = tf.keras.models.load_model(str(mdl))
    meta = joblib.load(meta)
    return model, meta

def pick_datafile():
    for p in DATA_FILE_CANDIDATES:
        if p.exists():
            return p
    raise FileNotFoundError("No processed dataset file found for inference.")

def prepare_input(meta):
    seq_len = int(meta.get("seq_len", 96))
    feature_cols = meta["feature_cols"]
    scaler = meta["scaler"]

    df = pd.read_parquet(pick_datafile())
    # drop timestamp-like cols
    tscols = [c for c in df.columns if "timestamp" in c.lower() or "open_time" in c.lower() or c.lower()=="date"]
    df = df.drop(columns=tscols, errors="ignore")

    feat_df = df[feature_cols].astype(float)
    X_all = feat_df.values
    X_scaled = scaler.transform(X_all).astype(np.float32)
    if len(X_scaled) < seq_len:
        raise RuntimeError("Not enough rows to form sequence for inference.")
    X_input = X_scaled[-seq_len:].reshape(1, seq_len, X_scaled.shape[1])
    return X_input

def get_binance_price():
    client = Client()  # public
    tick = client.get_symbol_ticker(symbol="BTCUSDT")
    return float(tick["price"])

def read_training_report():
    rpt = MODEL_DIR / "training_report.txt"
    if not rpt.exists():
        return None
    return rpt.read_text()

def infer_once():
    model, meta = load_model_and_meta()
    X = prepare_input(meta)
    preds = model.predict(X, verbose=0)
    pred_pct = preds[0][0]   # predicted percent-change targets (as trained)
    pred_prob = preds[1][0]  # classification probs

    curr_price = get_binance_price()
    now = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
    print(f"\n📌 BTCUSDT — {now}")
    print(f"💰 Current price (Binance): {curr_price:.6f}\n")

    report = read_training_report()
    if report:
        print("📄 Training report (validation):")
        # print only first 12 lines to avoid a huge dump
        lines = report.splitlines()
        print("\n".join(lines[:12]))
        print("... (report truncated)\n")

    print("📈 Predictions:")
    for i, h in enumerate(HORIZONS):
        pct = float(pred_pct[i])   # if your training used % change, interpret accordingly
        predicted_price = curr_price * (1.0 + pct / 100.0)
        prob = float(pred_prob[i])
        direction = "UP" if prob >= 0.5 else "DOWN"
        confidence = prob if prob >= 0.5 else (1 - prob)
        print(f"→ {h}: est_price={predicted_price:.6f} ({pct:+.4f}%), {direction} (conf {confidence*100:.1f}%)")

    print("\n✅ Inference done.\n")

if __name__ == "__main__":
    infer_once()
