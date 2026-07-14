# data/evaluate_1h_ensemble.py
"""
Load one or multiple trained hybrid models and run inference on the latest available
sequence from datasets/processed_1h/<SYMBOL>_1h_features.csv

Usage:
    python -m data.evaluate_1h_ensemble
"""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from datetime import datetime

SYMBOL = "BTCUSDT"
DATA_FILE = Path("datasets/processed_1h") / f"{SYMBOL}_1h_features.csv"
MODEL_DIRS = [
    Path("models") / f"{SYMBOL}_1h_hybrid",
    # add more trained model dirs to ensemble if you have them:
    # Path("models") / f"{SYMBOL}_1h_specialist_1",
    # Path("models") / f"{SYMBOL}_1h_specialist_2",
]

HORIZON_NAME = "1h"

def load_meta_and_prepare_input(model_dir):
    meta = joblib.load(model_dir / "scaler_and_cols.pkl")
    scaler = meta["scaler"]
    feat_cols = meta["feature_cols"]
    seq_len = int(meta.get("seq_len", 48))
    df = pd.read_csv(DATA_FILE, parse_dates=["timestamp"])
    # drop timestamp
    df_feat = df[feat_cols].astype(float)
    X_all = scaler.transform(df_feat.values).astype(np.float32)
    if len(X_all) < seq_len:
        raise RuntimeError("Not enough rows for inference.")
    X_input = X_all[-seq_len:].reshape(1, seq_len, X_all.shape[1])
    return X_input, seq_len

def get_current_price_from_file():
    df = pd.read_csv(DATA_FILE, parse_dates=["timestamp"])
    return float(df["close"].iloc[-1])

def main():
    # load inputs & run on each model
    models = []
    metas = []
    preds_reg = []
    preds_prob = []
    for mdir in MODEL_DIRS:
        if not (mdir / "best_model.keras").exists() and not (mdir / "best_model.h5").exists():
            print(f"⚠️ Model not found in {mdir}, skipping.")
            continue
        # prefer .keras if present
        mpath = mdir / "best_model.keras"
        if not mpath.exists():
            mpath = mdir / "best_model.h5"
        print("🔍 Loading model:", mpath)
        # custom_objects: SimpleAttention is only used in hybrid trainer above; we try to load without errors
        try:
            model = tf.keras.models.load_model(str(mpath), compile=False)
        except Exception:
            # fall back to compile False then recompile for predict (not needed)
            model = tf.keras.models.load_model(str(mpath), compile=False, custom_objects={})
        models.append((mdir, model))

    if not models:
        raise RuntimeError("No models available for ensemble.")

    # for simplicity, use the first model's scaler/cols to prepare input
    X_input, seq_len = load_meta_and_prepare_input(models[0][0])

    for mdir, model in models:
        preds = model.predict(X_input, verbose=0)
        reg = preds[0].reshape(-1)[0]
        prob = preds[1].reshape(-1)[0]
        preds_reg.append(reg)
        preds_prob.append(prob)

    # ensemble averages
    avg_reg = float(np.mean(preds_reg))
    avg_prob = float(np.mean(preds_prob))
    curr_price = get_current_price_from_file()
    predicted_price = curr_price * (1.0 + avg_reg / 100.0)
    direction = "UP" if avg_prob >= 0.5 else "DOWN"
    confidence = avg_prob if avg_prob >= 0.5 else 1 - avg_prob

    print(f"\n📌 {SYMBOL} — {datetime.utcnow().isoformat()} UTC")
    print(f"💰 Current price (from data file): {curr_price:.6f}")
    print(f"⟶ {HORIZON_NAME}: predicted_pct = {avg_reg:+.6f}%, price = {predicted_price:.6f}, {direction} (conf {confidence*100:.1f}%)")

    # print per-model details
    for (mdir, _), r, p in zip(models, preds_reg, preds_prob):
        print(f" - model {mdir.name}: pct={r:+.6f}%, prob={p:.4f}")

if __name__ == "__main__":
    main()
