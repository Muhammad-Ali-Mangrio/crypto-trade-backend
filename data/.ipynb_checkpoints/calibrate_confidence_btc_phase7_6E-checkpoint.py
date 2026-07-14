"""
calibrate_confidence_btc_phase7_6E.py
------------------------------------
Performs temperature scaling calibration for BTCUSDT hybrid models (1h, 6h, 12h, 24h)
and plots reliability diagrams for research visualization.

Outputs:
 - models/BTCUSDT_hybrid_calibration.json  (optimized temperature values)
 - models/BTCUSDT_hybrid_calibration.png   (reliability diagram)
"""

import numpy as np
import tensorflow as tf
import pandas as pd
import joblib
import json
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import brier_score_loss, log_loss

# ========== CONFIG ==========
MODEL_DIR_1H = Path("models/BTCUSDT_phase7_stage1")
MODEL_DIR_MULTI = Path("models/BTCUSDT_phase6E")
DATA_PATH = Path("datasets/processed_phase4/BTCUSDT_phase4.parquet")
OUT_JSON = Path("models/BTCUSDT_hybrid_calibration.json")
OUT_PNG = Path("models/BTCUSDT_hybrid_calibration.png")
SYMBOL = "BTCUSDT"

# ========== HELPERS ==========

def load_model_and_meta(model_dir):
    model = tf.keras.models.load_model(model_dir / "best_model.h5", compile=False)
    meta_path = model_dir / "scaler_and_cols.pkl"
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing scaler_and_cols.pkl in {model_dir}")
    meta = joblib.load(meta_path)
    return model, meta


def make_temp_scaled_probs(logits, T):
    logits = np.clip(logits, 1e-6, 1 - 1e-6)
    logit_values = np.log(logits / (1 - logits))
    scaled_logits = logit_values / T
    return 1 / (1 + np.exp(-scaled_logits))


def optimize_temperature(y_true, probs):
    Ts = np.linspace(0.5, 3.0, 50)
    best_T, best_loss = 1.0, 1e9
    for T in Ts:
        scaled = make_temp_scaled_probs(probs, T)
        loss = log_loss(y_true, scaled, eps=1e-7)
        if loss < best_loss:
            best_loss, best_T = loss, T
    brier = brier_score_loss(y_true, make_temp_scaled_probs(probs, best_T))
    return best_T, best_loss, brier


def evaluate_model(model_dir, horizon="1h"):
    model, meta = load_model_and_meta(model_dir)
    df = pd.read_parquet(DATA_PATH)
    print(f"📂 Using dataset: {DATA_PATH}")

    seq_len = meta["seq_len"]
    feat = meta["feature_cols"]
    tgt_col = f"dir_{horizon}"

    # Handle missing features gracefully
    missing = [f for f in feat if f not in df.columns]
    if missing:
        print(f"⚠️ Missing {len(missing)} features: {missing}")
        for m in missing:
            df[m] = 0.0  # fill missing with neutral zeros

    df = df[feat + [tgt_col]].dropna()

    X_all = df[feat].astype(np.float32).values
    y_cls = df[tgt_col].astype(int).values
    y_cls = y_cls[seq_len:]

    Xs = meta["scaler"].transform(X_all)
    X_seq = np.array([Xs[i:i+seq_len] for i in range(len(Xs) - seq_len)], dtype=np.float32)

    preds = model.predict(X_seq, verbose=0)[1].flatten()
    return y_cls, preds


def plot_reliability_diagram(results_dict):
    plt.figure(figsize=(8, 6))
    for horizon, vals in results_dict.items():
        y_true, probs = vals["y_true"], vals["probs"]
        bins = np.linspace(0, 1, 11)
        bin_centers, accs = [], []
        for i in range(len(bins) - 1):
            mask = (probs >= bins[i]) & (probs < bins[i + 1])
            if mask.sum() == 0:
                continue
            bin_acc = y_true[mask].mean()
            bin_conf = probs[mask].mean()
            bin_centers.append(bin_conf)
            accs.append(bin_acc)
        plt.plot(bin_centers, accs, marker="o", label=f"{horizon}")
    plt.plot([0, 1], [0, 1], "--", color="gray", label="Perfect Calibration")
    plt.title("Reliability Diagram — BTCUSDT Hybrid Models")
    plt.xlabel("Predicted Confidence")
    plt.ylabel("Empirical Accuracy")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(OUT_PNG)
    print(f"📊 Reliability diagram saved → {OUT_PNG}")


# ========== MAIN EXECUTION ==========

def main():
    results = {}
    calibration_meta = {}

    for horizon, model_dir in [
        ("1h", MODEL_DIR_1H),
        ("6h", MODEL_DIR_MULTI),
        ("12h", MODEL_DIR_MULTI),
        ("24h", MODEL_DIR_MULTI),
    ]:
        try:
            print(f"\n🔍 Calibrating {horizon} horizon...")
            y_true, raw_probs = evaluate_model(model_dir, horizon=horizon)
            T, logl, brier = optimize_temperature(y_true, raw_probs)
            calibration_meta[horizon] = {"T": float(T), "log_loss": float(logl), "brier": float(brier)}
            results[horizon] = {"y_true": y_true, "probs": make_temp_scaled_probs(raw_probs, T)}
            print(f"✅ {horizon}: Optimal T={T:.3f}, LogLoss={logl:.4f}, Brier={brier:.4f}")
        except Exception as e:
            print(f"⚠️ {horizon} skipped: {e}")

    with open(OUT_JSON, "w") as f:
        json.dump(calibration_meta, f, indent=2)
    print(f"\n✅ Saved calibrated temperatures → {OUT_JSON}")

    plot_reliability_diagram(results)


if __name__ == "__main__":
    main()
