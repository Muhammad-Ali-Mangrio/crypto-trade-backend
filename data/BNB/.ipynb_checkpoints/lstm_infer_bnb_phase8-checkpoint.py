# data/lstm_infer_bnb_phase8.py
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from binance.client import Client
from datetime import datetime

MODEL_DIR = Path("models/BNBUSDT/BNBUSDT_phase8")
DATA_FILE = Path("datasets/processed/BNB/BNBUSDT_phase8.parquet")
HORIZONS = ["1h","6h","12h","24h"]

def load_artifacts():
    model_path = MODEL_DIR / "best_model.h5"
    meta_path = MODEL_DIR / "scaler_and_cols.pkl"
    if not model_path.exists():
        raise FileNotFoundError("Model not found: " + str(model_path))
    model = tf.keras.models.load_model(str(model_path))
    meta = joblib.load(meta_path)
    return model, meta

def prepare_input(meta):
    seq_len = int(meta["seq_len"])
    feature_cols = meta["feature_cols"]
    scaler = meta["scaler"]

    df = pd.read_parquet(DATA_FILE)
    # drop timestamps if any:
    tscols = [c for c in df.columns if "timestamp" in c.lower() or "open_time" in c.lower()]
    df = df.drop(columns=tscols, errors="ignore")
    feat_df = df[feature_cols].astype(float)
    X_all = feat_df.values
    X_scaled = scaler.transform(X_all).astype("float32")
    if len(X_scaled) < seq_len:
        raise RuntimeError("Not enough rows to form sequence for inference")
    X_input = X_scaled[-seq_len:].reshape(1, seq_len, X_scaled.shape[1])
    return X_input

def get_binance_price(symbol="BNBUSDT"):
    client = Client()  # public
    tick = client.get_symbol_ticker(symbol=symbol)
    return float(tick["price"])

def infer_once():
    model, meta = load_artifacts()
    X_input = prepare_input(meta)
    pred = model.predict(X_input, verbose=0)
    pred_pct = pred[0][0]   # percent predictions
    pred_prob = pred[1][0]  # classification probs (sigmoid)
    curr_price = get_binance_price("BNBUSDT")
    now = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
    print(f"\n📌 BNBUSDT — {now}")
    print(f"💰 Current Binance price: {curr_price:.6f}\n")
    for i,h in enumerate(HORIZONS):
        pct = float(pred_pct[i])
        est = curr_price * (1.0 + pct/100.0)
        prob = float(pred_prob[i])
        direction = "UP" if prob >= 0.5 else "DOWN"
        conf = prob if prob >= 0.5 else 1-prob
        print(f"→ {h}: est={est:.6f} ({pct:+.4f}%), {direction} (conf {conf*100:.1f}%)")
    print("\n✅ Inference done.")

if __name__ == "__main__":
    infer_once()
