# data/lstm_infer_btc_phase6.py
"""
Phase-6 inference script for BTCUSDT
- Loads models/BTCUSDT_phase6/best_model.h5 and scaler_and_cols.pkl
- Uses Binance public client to get current price
- Predicts % change and direction for 1h,6h,12h,24h and prints results with confidence and reported val DIR_ACC
"""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from binance.client import Client
from datetime import datetime

MODEL_DIR = Path("models/BTCUSDT_phase6")
DATA_FILE = Path("datasets/processed_phase6/BTCUSDT_phase6.parquet")
HORIZONS = ["1h", "6h", "12h", "24h"]

def load_model_meta():
    mdl = MODEL_DIR / "best_model.h5"
    meta = MODEL_DIR / "scaler_and_cols.pkl"
    if not mdl.exists() or not meta.exists():
        raise FileNotFoundError("Model or meta missing - run training first.")
    model = tf.keras.models.load_model(str(mdl))
    metaobj = joblib.load(meta)
    return model, metaobj

def prepare_input(meta):
    seq_len = int(meta["seq_len"])
    feature_cols = meta["feature_cols"]
    scaler = meta["scaler"]

    df = pd.read_parquet(DATA_FILE)
    # drop timestamps
    tscols = [c for c in df.columns if "timestamp" in c.lower() or "open_time" in c.lower() or c.lower()=="date"]
    df_clean = df.drop(columns=tscols, errors="ignore")
    feat_df = df_clean[feature_cols].astype(float).fillna(0.0)
    X = feat_df.values
    Xs = scaler.transform(X).astype(np.float32)
    if len(Xs) < seq_len:
        raise RuntimeError(f"Not enough rows to form sequence for inference. Need seq_len={seq_len}")
    X_input = Xs[-seq_len:].reshape(1, seq_len, Xs.shape[1])
    return X_input

def get_binance_price(symbol="BTCUSDT"):
    client = Client()  # public
    tick = client.get_symbol_ticker(symbol=symbol)
    return float(tick["price"])

def read_report():
    rpt = MODEL_DIR / "training_report.txt"
    if rpt.exists():
        return rpt.read_text()
    return None

def infer_once():
    model, meta = load_model_meta()
    X_input = prepare_input(meta)
    preds = model.predict(X_input, verbose=0)
    pred_pct = preds[0][0]    # predicted percent changes
    pred_prob = preds[1][0]   # classification probabilities

    curr_price = get_binance_price("BTCUSDT")
    now = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
    print(f"\n📌 BTCUSDT — {now}")
    print(f"💰 Current price (Binance): {curr_price:.6f}\n")

    report_text = read_report()
    if report_text:
        print("📄 Training report (validation snapshot):")
        print(report_text)
        print("")

    for i, h in enumerate(HORIZONS):
        pct = float(pred_pct[i])   # percent (e.g. 0.5 means +0.5%)
        predicted_price = curr_price * (1.0 + pct / 100.0)
        prob = float(pred_prob[i])
        direction = "UP" if prob >= 0.5 else "DOWN"
        conf = prob if prob >= 0.5 else (1 - prob)
        print(f"⟶ {h}: price_est={predicted_price:.6f} ({pct:+.4f}%), {direction} (confidence {conf*100:.1f}%)")

    print("\n✅ Inference done.\n")

if __name__ == "__main__":
    infer_once()
