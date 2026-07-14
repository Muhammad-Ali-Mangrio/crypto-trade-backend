# data/lstm_infer_btc_phase5.py
"""
Live inference for BTCUSDT using models/BTCUSDT_phase5/best_model.h5
Outputs:
 - current price (from Binance public API)
 - predicted price for each horizon (computed from predicted % change)
 - predicted % change, classification direction & confidence
 - validation DIR_ACC read from training_report.txt (if exists)
"""
from pathlib import Path
import joblib
import pandas as pd
import numpy as np
import tensorflow as tf
from binance.client import Client
from datetime import datetime

MODEL_DIR = Path("models/BTCUSDT_phase5")
DATA_FILE = Path("datasets/processed_phase4/BTCUSDT_phase4.parquet")
HORIZONS = ["15m", "1h", "6h", "12h", "24h"]

def load_model_and_meta():
    mdl_path = MODEL_DIR / "best_model.h5"
    meta_path = MODEL_DIR / "scaler_and_cols.pkl"
    if not mdl_path.exists():
        raise FileNotFoundError(f"Model not found: {mdl_path} — run training first.")
    model = tf.keras.models.load_model(str(mdl_path))
    meta = joblib.load(meta_path)
    return model, meta

def prepare_input(meta):
    seq_len = int(meta.get("seq_len", 48))
    feature_cols = meta["feature_cols"]
    scaler = meta["scaler"]

    df = pd.read_parquet(DATA_FILE)
    # drop timestamps
    tscols = [c for c in df.columns if "timestamp" in c.lower() or "open_time" in c.lower() or c.lower()=="date"]
    df = df.drop(columns=tscols, errors="ignore")

    # keep only feature cols
    feat_df = df[feature_cols].astype(float)
    X_all = feat_df.values
    X_scaled = scaler.transform(X_all).astype(np.float32)
    if len(X_scaled) < seq_len:
        raise RuntimeError("Not enough rows to form sequence for inference. Need seq_len rows.")

    X_input = X_scaled[-seq_len:].reshape(1, seq_len, X_scaled.shape[1])
    return X_input

def get_binance_price():
    client = Client()  # public
    tick = client.get_symbol_ticker(symbol="BTCUSDT")
    return float(tick["price"])

def read_report():
    rpt = MODEL_DIR / "training_report.txt"
    if not rpt.exists():
        return None
    return rpt.read_text()

def infer_once():
    model, meta = load_model_and_meta()
    X_input = prepare_input(meta)
    preds = model.predict(X_input, verbose=0)
    pred_pct = preds[0][0]    # percent change predictions
    pred_prob = preds[1][0]   # classification probabilities (sigmoid)

    curr_price = get_binance_price()
    now = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
    print(f"\n📌 BTCUSDT — {now}")
    print(f"💰 Current price (Binance): {curr_price:.6f}\n")

    report_text = read_report()
    if report_text:
        print("📄 Training report (validation):")
        print(report_text)
        print("")

    for i, h in enumerate(HORIZONS):
        pct = float(pred_pct[i])     # percent predicted (e.g. +0.5 means +0.5%)
        predicted_price = curr_price * (1.0 + pct / 100.0)
        prob = float(pred_prob[i])
        direction = "UP" if prob >= 0.5 else "DOWN"
        confidence = prob if prob >= 0.5 else (1 - prob)
        print(f"⟶ {h}: price={predicted_price:.6f} ({pct:+.3f}%), {direction} (conf {confidence*100:.1f}%)")

    print("\n✅ Inference done.\n")

if __name__ == "__main__":
    infer_once()
