# data/lstm_infer_btc.py
from pathlib import Path
import joblib
import pandas as pd
import numpy as np
import tensorflow as tf
from binance.client import Client
from datetime import datetime

DATA_FILE = Path("datasets/processed_phase2/BTCUSDT_phase2.parquet")
MODEL_DIR = Path("models/BTCUSDT_phase3")
SEQ_LEN = 64
HORIZON_NAMES = ["15m", "1h", "6h", "12h", "24h"]

def load_model_and_scaler():
    mdl = tf.keras.models.load_model(MODEL_DIR / "best_model.h5")
    obj = joblib.load(MODEL_DIR / "scaler_and_cols.pkl")
    scaler = obj["scaler"]
    feature_cols = obj["feature_cols"]
    return mdl, scaler, feature_cols

def prepare_input(scaler, feature_cols):
    df = pd.read_parquet(DATA_FILE)
    # drop timestamps if any
    timestamp_cols = [c for c in df.columns if "timestamp" in c.lower() or "open_time" in c.lower() or c.lower()=="date"]
    df = df.drop(columns=timestamp_cols, errors="ignore")

    # keep only feature_cols (in case ordering differs)
    features_df = df[feature_cols].astype(float)
    X_all = features_df.values
    X_scaled = scaler.transform(X_all).astype(np.float32)
    if len(X_scaled) < SEQ_LEN:
        raise RuntimeError("not enough rows to form sequence")

    X_input = X_scaled[-SEQ_LEN:].reshape(1, SEQ_LEN, X_scaled.shape[1])
    return X_input, df

def live_price():
    client = Client()  # public
    tick = client.get_symbol_ticker(symbol="BTCUSDT")
    return float(tick["price"])

def infer_once():
    mdl, scaler, feature_cols = load_model_and_scaler()
    X_input, df_full = prepare_input(scaler, feature_cols)

    preds = mdl.predict(X_input, verbose=0)
    pred_reg = preds[0][0]  # shape (n_horizons,)
    pred_clf = preds[1][0]  # probabilities 0..1

    curr_price = live_price()
    now = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")

    print(f"\n📌 Symbol: BTCUSDT — {now}")
    print(f"💰 Current Price (binance): {curr_price:.6f}\n")

    for i, h in enumerate(HORIZON_NAMES):
        p = float(pred_reg[i])
        pct = (p - curr_price) / curr_price * 100.0
        prob = float(pred_clf[i])
        direction = "UP" if prob >= 0.5 else "DOWN"
        confidence = prob if prob >= 0.5 else 1 - prob
        print(f"⟶ {h}: {p:.6f} ({pct:+.3f}%), {direction} (conf {confidence*100:.2f}%)")

    print("\n✅ Inference complete.\n")

if __name__ == "__main__":
    infer_once()
