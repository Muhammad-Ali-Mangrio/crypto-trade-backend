# data/lstm_infer_btc_phase6E.py
"""
Inference for BTCUSDT with Phase-6E model.
Prints:
 - current price (Binance public endpoint)
 - predicted % change + predicted price for 1h,6h,12h,24h
 - predicted UP/DOWN with confidence (sigmoid output)
 - validation report (training) if available
"""
from pathlib import Path
import joblib
import pandas as pd
import numpy as np
import tensorflow as tf
from datetime import datetime
from binance.client import Client

MODEL_DIR = Path("models/BTCUSDT_phase6E")
DATA_FILE = Path("datasets/processed_phase6E/BTCUSDT_phase6E.parquet")
SCALER_META = MODEL_DIR / "scaler_and_cols.pkl"
MODEL_FILE = MODEL_DIR / "best_model.h5"
HORIZONS = ["1h", "6h", "12h", "24h"]


def load_model_and_meta():
    if not MODEL_FILE.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_FILE} — run training first.")
    if not SCALER_META.exists():
        raise FileNotFoundError(f"Meta not found: {SCALER_META} — run training first.")
    model = tf.keras.models.load_model(str(MODEL_FILE), compile=False)
    meta = joblib.load(SCALER_META)
    return model, meta


def prepare_input(meta):
    seq_len = int(meta.get("seq_len", 48))
    feature_cols = meta["feature_cols"]
    scaler = meta["scaler"]

    df = pd.read_parquet(DATA_FILE)
    # drop timestamp-like columns
    tscols = [c for c in df.columns if "timestamp" in c.lower() or "open_time" in c.lower() or c.lower()=="date"]
    df = df.drop(columns=tscols, errors="ignore")

    feat_df = df[feature_cols].astype(float)
    X_all = feat_df.values
    X_scaled = scaler.transform(X_all).astype(np.float32)
    if len(X_scaled) < seq_len:
        raise RuntimeError("Not enough rows for seq_len. Increase data or reduce seq_len.")

    X_input = X_scaled[-seq_len:].reshape(1, seq_len, X_scaled.shape[1])
    return X_input


def get_binance_price(symbol="BTCUSDT"):
    client = Client()
    tick = client.get_symbol_ticker(symbol=symbol)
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
    pred_pct = preds[0][0]    # regression percent predictions
    pred_prob = preds[1][0]   # sigmoid probs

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
