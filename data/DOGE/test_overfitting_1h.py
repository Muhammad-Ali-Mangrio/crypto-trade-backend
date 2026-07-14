import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from keras import layers
from sklearn.metrics import accuracy_score, mean_squared_error
from pathlib import Path

# ============================================================
# CUSTOM LAYER (EXACTLY SAME AS TRAINING)
# ============================================================
class PositionalEncoding(layers.Layer):
    def __init__(self, seq_len=None, d_model=None, **kwargs):
        super().__init__(**kwargs)
        self.seq_len = seq_len
        self.d_model = d_model

    def get_config(self):
        config = super().get_config()
        config.update({
            "seq_len": self.seq_len,
            "d_model": self.d_model
        })
        return config

    def build(self, input_shape):
        seq_len = self.seq_len or input_shape[1]
        d_model = self.d_model or input_shape[2]

        positions = np.arange(seq_len)[:, np.newaxis]
        dims = np.arange(d_model)[np.newaxis, :]
        angle_rates = 1 / np.power(10000, (2 * (dims // 2)) / np.float32(d_model))
        angle_rads = positions * angle_rates

        angle_rads[:, 0::2] = np.sin(angle_rads[:, 0::2])
        angle_rads[:, 1::2] = np.cos(angle_rads[:, 1::2])

        self.pos_encoding = tf.constant(angle_rads[np.newaxis, ...], dtype=tf.float32)
        super().build(input_shape)

    def call(self, x):
        return x + self.pos_encoding[:, : tf.shape(x)[1], :]


# ============================================================
# CUSTOM FOCAL LOSS (SAME AS TRAINING)
# ============================================================
def focal_loss(gamma=2.0, alpha=0.25):
    def fl(y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        bce = tf.keras.backend.binary_crossentropy(y_true, y_pred)
        p_t = y_true * y_pred + (1 - y_true) * (1 - y_pred)
        loss = alpha * tf.pow((1 - p_t), gamma) * bce
        return tf.reduce_mean(loss)
    return fl


# ============================================================
# PATHS
# ============================================================
MODEL_DIR = Path("models/DOGEUSDT/DOGEUSDT_phase7S_transformer_1h_Final")

DATA_FILE = Path("datasets/processed/DOGEUSDT/processed_phase7S_single/DOGEUSDT_phase7S_single.parquet")
HORIZON = "1h"


# ============================================================
# DATA LOADING
# ============================================================
def load_data(seq_len):
    df = pd.read_parquet(DATA_FILE)
    tscols = [c for c in df.columns if "timestamp" in c.lower()]
    df = df.drop(columns=tscols, errors="ignore").copy()

    tgt_pct = f"target_pct_{HORIZON}"
    tgt_dir = f"dir_{HORIZON}"

    feature_cols = [c for c in df.columns if c not in (tgt_pct, tgt_dir)]

    Xall = df[feature_cols].astype(np.float32).values
    yreg = df[tgt_pct].values
    ydir = df[tgt_dir].values

    saved = joblib.load(MODEL_DIR / "scaler_and_cols.pkl")
    scaler = saved["scaler"]
    seq_len = saved["seq_len"]

    Xnorm = scaler.transform(Xall)

    X_seq, yr, yd = [], [], []
    for i in range(len(Xnorm) - seq_len):
        X_seq.append(Xnorm[i:i+seq_len])
        yr.append(yreg[i+seq_len])
        yd.append(ydir[i+seq_len])

    return np.array(X_seq), np.array(yr), np.array(yd)


# ============================================================
# EVALUATE (No retraining)
# ============================================================
def evaluate():
    saved = joblib.load(MODEL_DIR / "scaler_and_cols.pkl")
    seq_len = saved["seq_len"]

    X, yr, yd = load_data(seq_len)

    # Use last 15% as validation
    n = len(X)
    split = int(0.85 * n)
    Xv, yv_reg, yv_dir = X[split:], yr[split:], yd[split:]

    # LOAD MODEL WITH PROPER CUSTOM OBJECTS
    model = tf.keras.models.load_model(
        str(MODEL_DIR / "best_model.h5"),
        custom_objects={
            "PositionalEncoding": PositionalEncoding,
            "fl": focal_loss()     # focal loss reference
        }
    )

    pred_reg, pred_clf = model.predict(Xv, verbose=0)
    pred_reg = pred_reg.flatten()
    pred_clf = pred_clf.flatten()

    rmse = mean_squared_error(yv_reg, pred_reg, squared=False)
    acc = accuracy_score(yv_dir, (pred_clf >= 0.5).astype(int))

    print("\n=========== SOL 1H Transformer Overfitting Test ===========")
    print(f"Validation Samples: {len(Xv)}")
    print(f"1h RMSE      = {rmse:.6f}")
    print(f"1h DIR_ACC   = {acc:.4f}")
    print("============================================================")


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    evaluate()
