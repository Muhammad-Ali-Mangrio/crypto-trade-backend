import numpy as np
import pandas as pd
import tensorflow as tf
from pathlib import Path
from sklearn.metrics import accuracy_score, mean_squared_error
import joblib

# ==========================================
# CONFIG
# ==========================================
MODEL_DIR = Path("models/ETHUSDT/ETHUSDT_phase6E")
MODEL_FILE = MODEL_DIR / "best_model.h5"
SCALER_FILE = MODEL_DIR / "scaler_and_cols.pkl"

DATA_FILE = Path("datasets/processed/ETHUSDT/processed_phase4/ETHUSDT_phase4.parquet")

HORIZONS = ["1h", "6h", "12h", "24h"]
TEST_HORIZONS = ["6h", "12h", "24h"]

LOSS_WEIGHTS = np.array([1.6, 1.3, 1.0, 0.9], dtype=np.float32)

# ==========================================
# ORIGINAL TRAINING LOSSES
# ==========================================
def weighted_mse(weights):
    w = tf.constant(weights.reshape((1, -1)), dtype=tf.float32)
    def loss(y_true, y_pred):
        per = tf.math.squared_difference(y_true, y_pred)
        return tf.reduce_mean(per * w)
    return loss

def weighted_bce(weights):
    w = tf.constant(weights.reshape((1, -1)), dtype=tf.float32)
    def loss(y_true, y_pred):
        eps = 1e-7
        y_pred = tf.clip_by_value(y_pred, eps, 1. - eps)
        per = -(y_true * tf.math.log(y_pred) + (1-y_true)*tf.math.log(1-y_pred))
        return tf.reduce_mean(per * w)
    return loss

# combined loss used in training (saved under name "loss")
def combined_loss(y_true, y_pred):
    # y_pred = [regression_output, classification_output]
    raise ValueError("combined_loss should NEVER be called. Only used for loading the model.")

# ==========================================
# LOAD DATA
# ==========================================
def load_and_prepare():
    print("Loading:", DATA_FILE)
    df = pd.read_parquet(DATA_FILE)

    tscols = [c for c in df.columns if "timestamp" in c.lower()]
    df = df.drop(columns=tscols, errors="ignore")

    target_pct_cols = [f"target_pct_{h}" for h in HORIZONS]
    dir_cols = [f"dir_{h}" for h in HORIZONS]

    feature_cols = [c for c in df.columns if c not in target_pct_cols + dir_cols]

    saved = joblib.load(SCALER_FILE)
    scaler = saved["scaler"]
    seq_len = saved["seq_len"]

    print("SEQ_LEN =", seq_len)

    X_all = scaler.transform(df[feature_cols].astype(np.float32))
    Y_reg = df[target_pct_cols].values.astype(np.float32)
    Y_dir = df[dir_cols].values.astype(np.float32)

    Xs, Yr, Yd = [], [], []
    n = len(X_all)

    for i in range(n - seq_len):
        Xs.append(X_all[i:i+seq_len])
        Yr.append(Y_reg[i+seq_len])
        Yd.append(Y_dir[i+seq_len])

    return np.array(Xs), np.array(Yr), np.array(Yd)

# ==========================================
# EVALUATION
# ==========================================
def evaluate():
    X, Yreg, Ydir = load_and_prepare()

    n = len(X)
    split = int(0.85 * n)
    Xv, Yr_v, Yd_v = X[split:], Yreg[split:], Ydir[split:]

    print("Loading model:", MODEL_FILE)
    model = tf.keras.models.load_model(
        str(MODEL_FILE),
        custom_objects={
            "weighted_mse": weighted_mse(LOSS_WEIGHTS),
            "weighted_bce": weighted_bce(LOSS_WEIGHTS),
            "loss": combined_loss     # FIX 🔥
        }
    )

    pred_reg, pred_clf = model.predict(Xv, verbose=0)

    print("\n=========== MULTI-HORIZON OVERFITTING TEST ===========")
    print(f"Validation samples: {len(Xv)}\n")

    for idx, h in enumerate(HORIZONS):
        if h not in TEST_HORIZONS:
            continue

        rmse = mean_squared_error(Yr_v[:, idx], pred_reg[:, idx], squared=False)
        acc = accuracy_score(Yd_v[:, idx], (pred_clf[:, idx] >= 0.5).astype(int))

        print(f"{h:3} → RMSE: {rmse:.6f} | DIR_ACC: {acc:.4f}")

    print("========================================================")


if __name__ == "__main__":
    evaluate()
