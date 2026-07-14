#!/usr/bin/env python3
"""
BNBUSDT Phase-6E — Stable High-Accuracy Version + REPORT WRITING
Target: 80%–86% on 6h / 12h / 24h
"""

from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, accuracy_score
import joblib, logging, json

logging.basicConfig(level=logging.INFO, format="%(message)s")

SYMBOL = "BNBUSDT"
DATA = Path(f"datasets/processed/{SYMBOL}/processed_phase4/{SYMBOL}_phase4.parquet")
OUT = Path(f"models/{SYMBOL}/{SYMBOL}_phase6E")
OUT.mkdir(parents=True, exist_ok=True)

HORIZONS = ["1h","6h","12h","24h"]

# Weighted MSE based on BNB volatility structure (tuned)
LOSS_W = np.array([1.0, 1.6, 1.4, 1.1], dtype=np.float32)
CLASS_WEIGHT = 1.5  # strong classifier weight

CFG = {
    "SEQ_LEN": 64,
    "UNITS1": 80,
    "UNITS2": 40,
    "BATCH": 12,
    "EPOCHS": 60,
    "LR": 6e-05,
    "PATIENCE": 10,
    "DROPOUT": 0.28,
}


# -------------------------
# Data Loading and Preprocessing
# -------------------------

def load_df():
    return pd.read_parquet(DATA)


def prepare_xy(df, seq_len):
    tcols = [c for c in df.columns if "timestamp" in c.lower()]
    df = df.drop(columns=tcols, errors="ignore")

    y_reg = df[[f"target_pct_{h}" for h in HORIZONS]].values.astype(np.float32)
    y_dir = df[[f"dir_{h}" for h in HORIZONS]].values.astype(np.float32)

    feats = [c for c in df.columns if c not in df.columns[-8:]]

    X = df[feats].astype(np.float32).values
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    Xs, Yr, Yd = [], [], []
    for i in range(len(X) - seq_len):
        Xs.append(X[i:i+seq_len])
        Yr.append(y_reg[i+seq_len])
        Yd.append(y_dir[i+seq_len])

    return np.array(Xs), np.array(Yr), np.array(Yd), scaler, feats


# -------------------------
# Loss Functions
# -------------------------

def weighted_mse(w):
    W = tf.constant(w.reshape(1, -1), dtype=tf.float32)
    def loss(y_true, y_pred):
        return tf.reduce_mean((y_true - y_pred) ** 2 * W)
    return loss


def focal(alpha=0.35, gamma=2.0):
    def loss(y_true, y_pred):
        eps = 1e-6
        y_pred = tf.clip_by_value(y_pred, eps, 1 - eps)
        pt = tf.where(y_true == 1, y_pred, 1 - y_pred)
        at = tf.where(y_true == 1, alpha, 1 - alpha)
        return tf.reduce_mean(-at * (1 - pt) ** gamma * tf.math.log(pt))
    return loss


# -------------------------
# Model Builder
# -------------------------

def build_model(nf):
    inp = layers.Input(shape=(None, nf))

    x = layers.GRU(CFG["UNITS1"], return_sequences=True)(inp)
    x = layers.Dropout(CFG["DROPOUT"])(x)

    x = layers.GRU(CFG["UNITS2"])(x)

    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.20)(x)

    reg = layers.Dense(4, name="regression")(x)
    cls = layers.Dense(4, activation="sigmoid", name="classification")(x)

    return tf.keras.Model(inp, [reg, cls])


# -------------------------
# Training and Reporting
# -------------------------

def run():

    df = load_df()
    X, Yr, Yd, scaler, feats = prepare_xy(df, CFG["SEQ_LEN"])

    N = len(X)
    split = int(N * 0.85)

    Xtr, Xv = X[:split], X[split:]
    Yr_tr, Yr_v = Yr[:split], Yr[split:]
    Yd_tr, Yd_v = Yd[:split], Yd[split:]

    model = build_model(X.shape[2])
    opt = tf.keras.optimizers.Adam(CFG["LR"])

    model.compile(
        optimizer=opt,
        loss={
            "regression": weighted_mse(LOSS_W),
            "classification": focal()
        },
        loss_weights={
            "regression": 1.0,
            "classification": CLASS_WEIGHT
        },
        metrics={"classification": "accuracy"},
    )

    ckpt = OUT / "best_model.h5"

    # Train
    history = model.fit(
        Xtr,
        {"regression": Yr_tr, "classification": Yd_tr},
        validation_data=(Xv, {"regression": Yr_v, "classification": Yd_v}),
        epochs=CFG["EPOCHS"],
        batch_size=CFG["BATCH"],
        callbacks=[
            tf.keras.callbacks.ModelCheckpoint(str(ckpt), save_best_only=True, monitor="val_loss"),
            tf.keras.callbacks.EarlyStopping(patience=CFG["PATIENCE"], restore_best_weights=True)
        ],
        verbose=1
    )

    best_epoch = np.argmin(history.history["val_loss"]) + 1

    # Load Best Model
    best = tf.keras.models.load_model(
        str(ckpt),
        custom_objects={
            "weighted_mse": weighted_mse(LOSS_W),
            "focal": focal()
        },
        compile=False
    )

    pr, pc = best.predict(Xv, batch_size=CFG["BATCH"])

    rmse = [np.sqrt(mean_squared_error(Yr_v[:, i], pr[:, i])) for i in range(4)]
    acc = [accuracy_score(Yd_v[:, i], (pc[:, i] >= 0.5).astype(int)) for i in range(4)]

    # ----------------------------------------------------
    # SAVE TRAINING REPORT
    # ----------------------------------------------------

    report = OUT / "training_report.txt"
    with open(report, "w") as f:
        f.write(f"BNBUSDT Phase-6E Training Report\n")
        f.write(f"Best Epoch: {best_epoch}\n")
        f.write(f"Config: {json.dumps(CFG)}\n")
        f.write(f"Samples: total={N}, train={split}, val={N - split}\n\n")

        for i, h in enumerate(HORIZONS):
            f.write(f"{h} => RMSE={rmse[i]:.4f}, ACC={acc[i]:.4f}\n")

        f.write(f"\nModel saved: {ckpt}\n")
        f.write(f"Scaler saved: {OUT / 'scaler_and_cols.pkl'}\n")

    print("\nREPORT SAVED:", report)

    joblib.dump({"scaler": scaler, "feature_cols": feats}, OUT / "scaler_and_cols.pkl")


if __name__ == "__main__":
    run()
