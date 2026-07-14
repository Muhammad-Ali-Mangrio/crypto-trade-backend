"""
ADA Phase-6E Multi-Task Model — Evaluation & Overfitting Check
--------------------------------------------------------------
Evaluates the saved model on validation-like data and reports:
 - RMSE for regression (6h, 12h, 24h)
 - Direction accuracy for classification (6h, 12h, 24h)
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from pathlib import Path
from sklearn.metrics import accuracy_score, mean_squared_error
import joblib

# ==========================================
# CONFIG
# ==========================================
SYMBOL = "ADAUSDT"
MODEL_DIR = Path(f"models/{SYMBOL}/{SYMBOL}_phase6E_multi")
MODEL_FILE = MODEL_DIR / "best_model.h5"
SCALER_FILE = MODEL_DIR / "scaler_and_cols.pkl"

DATA_FILE = Path(f"datasets/processed/{SYMBOL}/processed_phase4/{SYMBOL}_phase4.parquet")

HORIZONS = [6, 12, 24]  # only these exist in this model

# ==========================================
# LOAD DATA
# ==========================================
def load_and_prepare():
    print(f"📦 Loading data for {SYMBOL} from {DATA_FILE}")
    df = pd.read_parquet(DATA_FILE)

    reg_targets = [f"target_pct_{h}h" for h in HORIZONS]
    cls_targets = [f"dir_{h}h" for h in HORIZONS]

    # Drop timestamps and targets for feature extraction
    drop_cols = [
        "15m_timestamp", "1m_timestamp", "1h_timestamp",
        "4h_timestamp", "1d_timestamp"
    ] + reg_targets + cls_targets

    X = df.drop(columns=drop_cols, errors="ignore")
    y_reg = df[reg_targets]
    y_cls = df[cls_targets]

    saved = joblib.load(SCALER_FILE)
    scaler = saved["scaler"]
    feature_cols = saved["feature_cols"]

    X_scaled = scaler.transform(X[feature_cols])

    # Time-based split (same as training)
    n = len(X_scaled)
    train_end = int(n * 0.85)
    gap = 200
    val_start = train_end + gap

    Xv = X_scaled[val_start:]
    Yr_v = y_reg.iloc[val_start:].values
    Yd_v = y_cls.iloc[val_start:].values

    print(f"✅ Validation samples: {len(Xv)}")
    return Xv, Yr_v, Yd_v

# ==========================================
# EVALUATION
# ==========================================
def evaluate():
    Xv, Yr_v, Yd_v = load_and_prepare()

    print(f"📂 Loading model from {MODEL_FILE}")
    model = tf.keras.models.load_model(str(MODEL_FILE), compile=True)

    preds = model.predict(Xv, verbose=1)
    preds_reg = np.array(preds[:3]).squeeze().T
    preds_cls = np.array(preds[3:]).squeeze().T

    print("\n=========== ADA MULTI-HORIZON VALIDATION REPORT ===========")
    for i, h in enumerate(HORIZONS):
        rmse = mean_squared_error(Yr_v[:, i], preds_reg[:, i], squared=False)
        acc = accuracy_score(Yd_v[:, i], (preds_cls[:, i] >= 0.5).astype(int))
        print(f"{h:>3}h → RMSE: {rmse:.6f} | DIR_ACC: {acc:.4f}")
    print("===========================================================\n")

# ==========================================
# RUN
# ==========================================
if __name__ == "__main__":
    evaluate()
