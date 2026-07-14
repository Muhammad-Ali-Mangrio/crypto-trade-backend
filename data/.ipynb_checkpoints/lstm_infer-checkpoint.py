"""
Inference for hybrid model: current + 15m/1h/6h/12h/24h forecasting
"""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from datetime import datetime

PROC = Path("datasets/processed")
MODELS = Path("models")

SYMBOL = "BTCUSDT"  # test 1 currency first

SEQ_LEN = 64  # must match training config
HORIZON_NAMES = ["15m", "1h", "6h", "12h", "24h"]
ANCHOR_TF = "15m"

def load_latest_data(symbol):
    path = PROC / f"{symbol}_multi.parquet"
    if not path.exists():
        print("❌ Processed dataset missing:", path)
        return None
    df = pd.read_parquet(path)
    df = df.sort_index()
    return df

def load_model_files(symbol):
    base = MODELS / symbol

    model_candidates = [
        base / "best_model.keras",
        base / "best_model.h5",
        base / "best_model"
    ]

    model_path = None
    for p in model_candidates:
        if p.exists():
            model_path = p
            break

    if model_path is None:
        print("❌ No trained model found in", base)
        return None, None

    scaler_path = base / "scaler.pkl"
    if not scaler_path.exists():
        print("❌ scaler.pkl missing:", scaler_path)
        return None, None

    print(f"✅ Loading model: {model_path.name}")
    model = tf.keras.models.load_model(model_path)
    scaler = joblib.load(scaler_path)
    return model, scaler


def prepare_input(df, scaler):
    target_cols = [f"target_{h}" for h in HORIZON_NAMES]

    feats = df.drop(columns=target_cols, errors="ignore").select_dtypes(include=[np.number]).fillna(0)

    if len(feats) < SEQ_LEN:
        print("❌ Not enough data for sequence")
        return None

    X_scaled = scaler.transform(feats.values)
    X_last = X_scaled[-SEQ_LEN:]
    return np.expand_dims(X_last, axis=0)


def predict_once():
    df = load_latest_data(SYMBOL)
    if df is None:
        return

    model, scaler = load_model_files(SYMBOL)
    if model is None:
        return

    X_input = prepare_input(df, scaler)
    if X_input is None:
        return

    preds_reg, preds_clf = model.predict(X_input, verbose=0)
    preds_reg = preds_reg[0]
    preds_clf = preds_clf[0]

    current_price = df[f"{ANCHOR_TF}_close"].iloc[-1]

    print("\n📌 Symbol:", SYMBOL)
    print("⏱️ Time:", datetime.utcnow(), "UTC")
    print(f"💰 Current {ANCHOR_TF} Price: {current_price:.2f}\n")

    df_res = pd.DataFrame({
        "horizon": HORIZON_NAMES,
        "pred_price": preds_reg,
        "direction_prob": preds_clf
    })

    df_res["future_change_pct"] = ((df_res.pred_price - current_price) / current_price) * 100

    print("📈 Predictions:")
    for _, r in df_res.iterrows():
        direction = "⬆️ UP" if r.direction_prob > 0.50 else "⬇️ DOWN"
        print(f"⟶ {r.horizon:>3}: {r.pred_price:.2f} ({r.future_change_pct:+.2f}%) | "
              f"{direction} ({r.direction_prob*100:.1f}% confidence)")

    print("\n✅ Forecasting complete.\n")


if __name__ == "__main__":
    predict_once()
