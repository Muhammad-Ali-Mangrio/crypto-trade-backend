import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from pathlib import Path
from sklearn.metrics import mean_squared_error, accuracy_score

# ----------------------------
# CONFIG
# ----------------------------
DATA_FILE = Path("datasets/processed/BTCUSDT/processed_phase4/BTCUSDT_phase4.parquet")
MODEL_DIR = Path("models/BTCUSDT/BTCUSDT_phase6E")
MODEL_FILE = MODEL_DIR / "best_model.h5"
SCALER_FILE = MODEL_DIR / "scaler_and_cols.pkl"

HORIZONS = ["1h", "6h", "12h", "24h"]


# ----------------------------
# Load Model + Custom Losses
# ----------------------------
def weighted_mse(weights):
    w = tf.constant(weights.reshape((1, -1)), dtype=tf.float32)

    def loss(y_true, y_pred):
        per = tf.square(y_true - y_pred)
        return tf.reduce_mean(per * w)

    return loss


def weighted_bce(weights):
    w = tf.constant(weights.reshape((1, -1)), dtype=tf.float32)

    def loss(y_true, y_pred):
        eps = 1e-7
        y_pred = tf.clip_by_value(y_pred, eps, 1 - eps)
        per = -(y_true * tf.math.log(y_pred) + (1 - y_true) * tf.math.log(1 - y_pred))
        return tf.reduce_mean(per * w)

    return loss


def get_custom_objects():
    WEIGHTS = np.array([1.6, 1.3, 1.0, 0.9], dtype=np.float32)
    return {
        "loss": weighted_mse(WEIGHTS),
        "regression_loss": weighted_mse(WEIGHTS),
        "classification_loss": weighted_bce(WEIGHTS),
        "weighted_mse": weighted_mse(WEIGHTS),
        "weighted_bce": weighted_bce(WEIGHTS),
    }


# ----------------------------
# Load & Preprocess Data
# ----------------------------
def load_dataset():
    df = pd.read_parquet(DATA_FILE)

    # Remove timestamp columns exactly like training
    tscols = [c for c in df.columns if "timestamp" in c.lower() or "open_time" in c.lower()]
    df = df.drop(columns=tscols, errors="ignore")

    # Target columns
    reg_cols = [f"target_pct_{h}" for h in HORIZONS]
    dir_cols = [f"dir_{h}" for h in HORIZONS]

    return df, reg_cols, dir_cols


def build_sequences(df, feature_cols, reg_cols, dir_cols, seq_len, scaler):
    Xall = df[feature_cols].values.astype(np.float32)
    Xscaled = scaler.transform(Xall)

    Yreg = df[reg_cols].values.astype(np.float32)
    Ycls = df[dir_cols].values.astype(np.float32)

    Xs, Yrs, Ycs = [], [], []
    n = len(df)

    for i in range(n - seq_len):
        Xs.append(Xscaled[i:i + seq_len])
        Yrs.append(Yreg[i + seq_len])
        Ycs.append(Ycls[i + seq_len])

    return np.array(Xs), np.array(Yrs), np.array(Ycs)


# ----------------------------
# MAIN EVALUATION
# ----------------------------
def run():
    print("\n=== Phase-6E Correct Evaluation ===\n")

    df, reg_cols, dir_cols = load_dataset()
    saved = joblib.load(SCALER_FILE)

    scaler = saved["scaler"]
    feature_cols = saved["feature_cols"]
    seq_len = saved["seq_len"]

    X, yreg, ycls = build_sequences(df, feature_cols, reg_cols, dir_cols, seq_len, scaler)

    # SAME SPLIT AS TRAINING (85/15)
    n = len(X)
    split = int(0.85 * n)

    Xv = X[split:]
    yv_reg = yreg[split:]
    yv_cls = ycls[split:]

    # Load best model correctly
    model = tf.keras.models.load_model(MODEL_FILE, custom_objects=get_custom_objects())

    # Predict
    pred_reg, pred_cls = model.predict(Xv, batch_size=32)

    print(f"\nValidation samples: {len(Xv)}\n")
    print("Horizon Results:")

    for i, h in enumerate(HORIZONS):
        rmse = mean_squared_error(yv_reg[:, i], pred_reg[:, i], squared=False)
        acc = accuracy_score(yv_cls[:, i], (pred_cls[:, i] >= 0.5).astype(int))
        print(f"{h}: RMSE={rmse:.5f}, ACC={acc:.4f}")

    print("\nDone.\n")


if __name__ == "__main__":
    run()
