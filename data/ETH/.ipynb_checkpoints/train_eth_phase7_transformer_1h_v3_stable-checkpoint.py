# ============================================================
# Phase 7S - Transformer 1h Model (Stable Version, No WarmupCosine)
# ============================================================

import os
import traceback
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, mean_squared_error

# ------------------------------------------------------------
# CONFIG
# ------------------------------------------------------------

SYMBOL = "ETHUSDT"
DATA_FILE = Path(f"datasets/processed/{SYMBOL}/processed_phase7S_single/{SYMBOL}_phase7S_single.parquet")
OUT_DIR = Path(f"models/{SYMBOL}/{SYMBOL}_phase7S_transformer_1h_v3_stable")
OUT_DIR.mkdir(parents=True, exist_ok=True)

CFG = {
    "SEQ_LEN": 32,
    "BATCH": 16,
    "EPOCHS": 40,
    "LR": 2e-4,                     # FIXED LR — OPTION C
    "WEIGHT_DECAY": 5e-5,
    "D_MODEL": 64,
    "NUM_HEADS": 4,
    "FF_DIM": 128,
    "NUM_LAYERS": 3,
    "DROPOUT": 0.2,
    "ATTN_DROPOUT": 0.1,
    "FFN_DROPOUT": 0.2,
    "LABEL_SMOOTH": 0.01,
    "PATIENCE": 6,
    "CLIPNORM": 1.0,
}

HORIZON = "1h"

# Fix randomness
np.random.seed(42)
tf.random.set_seed(42)


# ------------------------------------------------------------
# Positional Encoding
# ------------------------------------------------------------
class PositionalEncoding(layers.Layer):
    def __init__(self, seq_len=None, d_model=None, **kwargs):
        super().__init__(**kwargs)
        self.seq_len = seq_len
        self.d_model = d_model

    def get_config(self):
        return {
            **super().get_config(),
            "seq_len": self.seq_len,
            "d_model": self.d_model
        }

    def build(self, input_shape):
        seq_len = self.seq_len or input_shape[1]
        d_model = self.d_model or input_shape[2]

        positions = np.arange(seq_len)[:, np.newaxis]
        dims = np.arange(d_model)[np.newaxis, :]
        angles = 1 / np.power(10000, (2 * (dims // 2)) / d_model)
        angle_rads = positions * angles

        angle_rads[:, 0::2] = np.sin(angle_rads[:, 0::2])
        angle_rads[:, 1::2] = np.cos(angle_rads[:, 1::2])

        self.pos_encoding = tf.constant(angle_rads[np.newaxis, ...], dtype=tf.float32)

    def call(self, x):
        return x + self.pos_encoding[:, :tf.shape(x)[1], :]


# ------------------------------------------------------------
# Transformer Block
# ------------------------------------------------------------
def transformer_encoder(d_model, num_heads, ff_dim, dropout, attn_dropout, l2):
    def block(x):
        # Multi-head attention
        attn = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=d_model // num_heads,
            dropout=attn_dropout
        )(x, x)

        attn = layers.Dropout(dropout)(attn)
        out1 = layers.LayerNormalization()(x + attn)

        # FFN
        ff = layers.Dense(ff_dim, activation="relu", kernel_regularizer=regularizers.l2(l2))(out1)
        ff = layers.Dropout(dropout)(ff)
        ff = layers.Dense(d_model, kernel_regularizer=regularizers.l2(l2))(ff)
        ff = layers.Dropout(dropout)(ff)

        return layers.LayerNormalization()(out1 + ff)
    return block


# ------------------------------------------------------------
# Load + Sequence Builder
# ------------------------------------------------------------
def prepare_xy(df, seq_len):
    tscols = [c for c in df.columns if "timestamp" in c.lower() or "date" in c.lower()]
    df = df.drop(columns=tscols, errors="ignore")

    tgt_pct = f"target_pct_{HORIZON}"
    tgt_dir = f"dir_{HORIZON}"

    feature_cols = [c for c in df.columns if c not in (tgt_pct, tgt_dir)]

    X_all = df[feature_cols].astype(np.float32).values
    y_reg = df[tgt_pct].astype(np.float32).values
    y_dir = df[tgt_dir].astype(np.float32).values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_all)

    Xs, Yr, Yd = [], [], []
    for i in range(len(X_scaled) - seq_len):
        Xs.append(X_scaled[i:i+seq_len])
        Yr.append(y_reg[i+seq_len])
        Yd.append(y_dir[i+seq_len])

    return np.array(Xs), np.array(Yr), np.array(Yd), scaler, feature_cols


# ------------------------------------------------------------
# Build Final Model
# ------------------------------------------------------------
def build_model(n_features, seq_len):
    inp = layers.Input(shape=(seq_len, n_features))

    x = layers.Dense(CFG["D_MODEL"], kernel_regularizer=regularizers.l2(CFG["WEIGHT_DECAY"]))(inp)
    x = PositionalEncoding(seq_len=seq_len, d_model=CFG["D_MODEL"])(x)

    for _ in range(CFG["NUM_LAYERS"]):
        x = transformer_encoder(
            CFG["D_MODEL"],
            CFG["NUM_HEADS"],
            CFG["FF_DIM"],
            CFG["DROPOUT"],
            CFG["ATTN_DROPOUT"],
            CFG["WEIGHT_DECAY"]
        )(x)

    x = layers.LayerNormalization()(x)
    x = x[:, -1, :]  # last timestep

    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(CFG["FFN_DROPOUT"])(x)

    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(CFG["FFN_DROPOUT"])(x)

    reg = layers.Dense(1, name="regression")(x)
    clf = layers.Dense(1, activation="sigmoid", name="classification")(x)

    return keras.Model(inp, [reg, clf])


# ------------------------------------------------------------
# MAIN TRAIN FUNCTION
# ------------------------------------------------------------
def run():
    print("Loading data:", DATA_FILE)
    df = pd.read_parquet(DATA_FILE)

    X, yreg, ydir, scaler, feats = prepare_xy(df, CFG["SEQ_LEN"])

    split = int(0.85 * len(X))
    Xtr, Xv = X[:split], X[split:]
    ytr_r, yv_r = yreg[:split], yreg[split:]
    ytr_d, yv_d = ydir[:split], ydir[split:]

    model = build_model(X.shape[2], CFG["SEQ_LEN"])

    # -------- FIXED LR ADAMW (Option C applied) --------
    optimizer = tf.keras.optimizers.AdamW(
        learning_rate=CFG["LR"],
        weight_decay=CFG["WEIGHT_DECAY"],
        clipnorm=CFG["CLIPNORM"]
    )

    bce = tf.keras.losses.BinaryCrossentropy(label_smoothing=CFG["LABEL_SMOOTH"])

    model.compile(
        optimizer=optimizer,
        loss={"regression": "mse", "classification": bce},
        loss_weights={"regression": 1.0, "classification": 0.8},
        metrics={"classification": "accuracy"}
    )

    ckpt = OUT_DIR / "best_model.h5"

    callbacks = [
        keras.callbacks.ModelCheckpoint(str(ckpt), save_best_only=True, monitor="val_loss"),
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=CFG["PATIENCE"], restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6)
    ]

    train_ds = tf.data.Dataset.from_tensor_slices(
        (Xtr, {"regression": ytr_r, "classification": ytr_d})
    ).shuffle(2000).batch(CFG["BATCH"]).prefetch(tf.data.AUTOTUNE)

    val_ds = tf.data.Dataset.from_tensor_slices(
        (Xv, {"regression": yv_r, "classification": yv_d})
    ).batch(CFG["BATCH"])

    hist = model.fit(train_ds, validation_data=val_ds, epochs=CFG["EPOCHS"], callbacks=callbacks)

    joblib.dump({"scaler": scaler, "feature_cols": feats, "seq_len": CFG["SEQ_LEN"]}, OUT_DIR / "scaler_and_cols.pkl")

    # Evaluate
    best = tf.keras.models.load_model(
        str(ckpt),
        custom_objects={"PositionalEncoding": PositionalEncoding}
    )
    pred_r, pred_d = best.predict(Xv)

    rmse = mean_squared_error(yv_r, pred_r.flatten(), squared=False)
    acc = accuracy_score(yv_d, (pred_d.flatten() >= 0.5).astype(int))

    print("\n===== FINAL RESULT (Stable, No Warmup) =====")
    print("1h RMSE:", rmse)
    print("1h DIR_ACC:", acc)
    print("Saved to:", OUT_DIR)


if __name__ == "__main__":
    run()
