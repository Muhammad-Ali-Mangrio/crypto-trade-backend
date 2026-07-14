"""
BTCUSDT Fine-tuning Script — Phase-6E
Author: Yash & ChatGPT | Version: Final Stable (No Dimension Errors)

This script fine-tunes the previously trained multi-horizon LSTM model using
the saved best_model.h5 and meta.pkl (feature list, scaler, seq_len).
"""

import os
import numpy as np
import pandas as pd
import tensorflow as tf
import pickle
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from sklearn.preprocessing import StandardScaler
from tensorflow.keras import backend as K


# -------------------------------------------------------------
# ✅ CONFIGURATION
# -------------------------------------------------------------
CFG = {
    "SEQ_LEN": 64,
    "BATCH": 8,
    "EPOCHS": 30,
    "LR": 5e-4,
    "MODEL_DIR": "models/BTCUSDT_phase6E",
    "DATA_PATH": "data/BTCUSDT_finetune.csv",  # replace with actual fine-tune CSV
    "WEIGHTS_REG": [1.0, 1.2, 1.3, 1.4],
    "WEIGHTS_CLS": [1.0, 1.1, 1.2, 1.3],
}


# -------------------------------------------------------------
# ✅ LOSS FUNCTIONS — FIXED FOR DIMENSION SAFETY
# -------------------------------------------------------------
def make_weighted_mse(weights):
    """Weighted MSE that applies per-output scaling."""
    w_tf = tf.constant(np.array(weights, dtype=np.float32), dtype=tf.float32)

    def loss(y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred, tf.float32)
        out_dim = tf.shape(y_pred)[-1]
        idx = tf.range(out_dim)
        w_slice = tf.gather(w_tf, idx)
        w_slice = tf.reshape(w_slice, (1, -1))
        per = tf.square(y_true - y_pred) * w_slice
        return tf.reduce_mean(per)
    return loss


def make_weighted_bce(weights):
    """Weighted binary crossentropy with preserved dimensions."""
    w_tf = tf.constant(np.array(weights, dtype=np.float32), dtype=tf.float32)

    def loss(y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred, tf.float32)
        out_dim = tf.shape(y_pred)[-1]
        idx = tf.range(out_dim)
        w_slice = tf.gather(w_tf, idx)
        w_slice = tf.reshape(w_slice, (1, -1))  # (1, out_dim)

        eps = K.epsilon()
        y_pred = tf.clip_by_value(y_pred, eps, 1. - eps)
        per = -(y_true * tf.math.log(y_pred) + (1. - y_true) * tf.math.log(1. - y_pred))
        weighted = per * w_slice
        return tf.reduce_mean(weighted)
    return loss


# -------------------------------------------------------------
# ✅ DATA LOADING UTILITIES
# -------------------------------------------------------------
def load_meta():
    meta_path = os.path.join(CFG["MODEL_DIR"], "meta.pkl")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"Missing meta.pkl at {meta_path}")
    with open(meta_path, "rb") as f:
        meta = pickle.load(f)
    return meta


def make_sequences(X, y_reg, y_cls, seq_len):
    """Create rolling sequences for LSTM."""
    Xs, ysr, ysc = [], [], []
    for i in range(len(X) - seq_len):
        Xs.append(X[i:i + seq_len])
        ysr.append(y_reg[i + seq_len])
        ysc.append(y_cls[i + seq_len])
    return np.array(Xs), np.array(ysr), np.array(ysc)


def load_data():
    print("📦 Loading fine-tune data...")
    df = pd.read_csv(CFG["DATA_PATH"])
    print(f"✅ Dataset loaded: {df.shape}")

    meta = load_meta()
    feature_cols = meta["feature_cols"]
    scaler = meta["scaler"]
    seq_len = meta.get("seq_len", CFG["SEQ_LEN"])

    # Drop non-numeric columns (timestamps, strings)
    numeric_df = df.select_dtypes(include=[np.number])
    dropped = [c for c in df.columns if c not in numeric_df.columns]
    if dropped:
        print(f"⚠️ Dropped non-numeric columns: {dropped}")

    # Add missing columns (padding)
    for col in feature_cols:
        if col not in numeric_df.columns:
            numeric_df[col] = 0.0
            print(f"⚠️ Missing feature '{col}' added with zeros")

    # Reorder columns to match meta
    X = numeric_df[feature_cols].values

    # Fit new scaler if shape mismatch
    if X.shape[1] != scaler.mean_.shape[0]:
        print(f"⚠️ Feature count mismatch ({X.shape[1]} vs {scaler.mean_.shape[0]}). Re-fitting scaler.")
        scaler = StandardScaler().fit(X)
    X_scaled = scaler.transform(X)

    # Prepare target arrays
    y_reg = df[["pred_1h", "pred_6h", "pred_12h", "pred_24h"]].values
    y_cls = df[["dir_1h", "dir_6h", "dir_12h", "dir_24h"]].values

    # Build sequences
    Xs, ysr, ysc = make_sequences(X_scaled, y_reg, y_cls, seq_len)
    split = int(len(Xs) * 0.85)
    Xtr, Xv = Xs[:split], Xs[split:]
    ytr_r, yv_r = ysr[:split], ysr[split:]
    ytr_c, yv_c = ysc[:split], ysc[split:]

    print(f"Built sequences: {Xs.shape} | Train/Val: {Xtr.shape}/{Xv.shape}")
    return (Xtr, ytr_r, ytr_c), (Xv, yv_r, yv_c)


# -------------------------------------------------------------
# ✅ MAIN FINE-TUNE PROCEDURE
# -------------------------------------------------------------
def run_finetune():
    print("🚀 Fine-tuning (meta-aware, fully fixed)...")
    (Xtr, ytr_r, ytr_c), (Xv, yv_r, yv_c) = load_data()

    train_ds = tf.data.Dataset.from_tensor_slices((Xtr, (ytr_r, ytr_c))).batch(CFG["BATCH"]).prefetch(tf.data.AUTOTUNE)
    val_ds = tf.data.Dataset.from_tensor_slices((Xv, (yv_r, yv_c))).batch(CFG["BATCH"]).prefetch(tf.data.AUTOTUNE)

    model_path = os.path.join(CFG["MODEL_DIR"], "best_model.h5")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")

    print(f"📦 Loading model from {model_path}")
    model = tf.keras.models.load_model(
        model_path,
        custom_objects={
            "loss": make_weighted_mse(CFG["WEIGHTS_REG"]),
            "binary_crossentropy": make_weighted_bce(CFG["WEIGHTS_CLS"]),
        },
        compile=False,
    )

    # Recompile with consistent weighted losses
    model.compile(
        optimizer=tf.keras.optimizers.Adam(CFG["LR"]),
        loss={
            "regression": make_weighted_mse(CFG["WEIGHTS_REG"]),
            "classification": make_weighted_bce(CFG["WEIGHTS_CLS"]),
        },
        loss_weights={"regression": 1.0, "classification": 1.0},
        metrics={"classification": ["accuracy"]},
    )

    print(f"Model input shape: {model.input_shape}")

    # Callbacks
    cbs = [
        EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, verbose=1),
        ModelCheckpoint(os.path.join(CFG["MODEL_DIR"], "finetuned_model.h5"), save_best_only=True),
    ]

    # Train
    hist = model.fit(train_ds, validation_data=val_ds, epochs=CFG["EPOCHS"], callbacks=cbs, verbose=1)

    print("✅ Fine-tuning complete. Best weights saved to:", os.path.join(CFG["MODEL_DIR"], "finetuned_model.h5"))


# -------------------------------------------------------------
# ✅ ENTRY POINT
# -------------------------------------------------------------
if __name__ == "__main__":
    try:
        run_finetune()
    except Exception as e:
        print("❌ Fatal error during fine-tune:", str(e))
        raise
