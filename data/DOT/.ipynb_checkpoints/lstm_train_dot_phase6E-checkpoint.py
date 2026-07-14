#!/usr/bin/env python3
"""
DOT Phase-6E High-Accuracy Trainer (80%+ 6h tuned)
"""

from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, accuracy_score
import joblib, logging, json

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

SYMBOL = "DOTUSDT"
DATA = Path(f"datasets/processed/{SYMBOL}/processed_phase4/{SYMBOL}_phase4.parquet")
OUT = Path(f"models/{SYMBOL}/{SYMBOL}_phase6E")
OUT.mkdir(parents=True, exist_ok=True)

HORIZONS = ["1h", "6h", "12h", "24h"]
LOSS_W = np.array([1.0, 1.55, 1.35, 1.0], dtype=np.float32)

CFG = {
    "SEQ_LEN": 72,
    "UNITS1": 72,
    "UNITS2": 36,
    "BATCH": 12,
    "EPOCHS": 55,
    "LR": 6e-05,
    "PATIENCE": 10,
    "DROPOUT": 0.20,
}

def load_df():
    return pd.read_parquet(DATA)

def prepare_xy(df, seq_len):
    ts = [c for c in df.columns if "timestamp" in c.lower()]
    df = df.drop(columns=ts, errors="ignore")

    y_reg = df[[f"target_pct_{h}" for h in HORIZONS]].values.astype(np.float32)
    y_dir = df[[f"dir_{h}" for h in HORIZONS]].values.astype(np.float32)

    feats = [c for c in df.columns if c not in df.columns[-8:]]
    X = df[feats].values.astype(np.float32)

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    seqs, yr, yd = [], [], []

    for i in range(len(X) - seq_len):
        seqs.append(X[i:i+seq_len])
        yr.append(y_reg[i+seq_len])
        yd.append(y_dir[i+seq_len])

    return np.array(seqs), np.array(yr), np.array(yd), scaler, feats

def weighted_mse(w):
    W = tf.constant(w.reshape((1,-1)), dtype=tf.float32)
    def loss(y_true, y_pred):
        return tf.reduce_mean((y_true - y_pred)**2 * W)
    return loss

def focal(g=2.0, a=0.25):
    def loss(y_true, y_pred):
        eps = 1e-7
        y_pred = tf.clip_by_value(y_pred, eps, 1-eps)
        p = tf.where(y_true == 1, y_pred, 1-y_pred)
        alpha = tf.where(y_true == 1, a, 1-a)
        return tf.reduce_mean(-alpha * (1-p)**g * tf.math.log(p))
    return loss

def build_model(nf):
    inp = layers.Input(shape=(None, nf))
    x = layers.GRU(CFG["UNITS1"], return_sequences=True)(inp)
    x = layers.Dropout(CFG["DROPOUT"])(x)
    x = layers.GRU(CFG["UNITS2"])(x)
    x = layers.Dense(64, activation="relu")(x)

    reg = layers.Dense(4, name="regression")(x)
    cls = layers.Dense(4, activation="sigmoid", name="classification")(x)
    return tf.keras.Model(inp, [reg, cls])

def run():
    df = load_df()
    X, Yr, Yd, scaler, feats = prepare_xy(df, CFG["SEQ_LEN"])
    N = len(X)
    split = int(0.85*N)

    Xtr, Xv = X[:split], X[split:]
    Yr_tr, Yr_v = Yr[:split], Yr[split:]
    Yd_tr, Yd_v = Yd[:split], Yd[split:]

    model = build_model(X.shape[2])
    opt = tf.keras.optimizers.Adam(CFG["LR"])

    model.compile(
        optimizer=opt,
        loss={"regression": weighted_mse(LOSS_W), "classification": focal()},
        loss_weights={"regression":1.0, "classification":1.2},
        metrics={"classification":"accuracy"},
    )

    ckpt = OUT / "best_model.h5"

    cb = tf.keras.callbacks.ModelCheckpoint(str(ckpt), save_best_only=True)
    es = tf.keras.callbacks.EarlyStopping(patience=CFG["PATIENCE"], restore_best_weights=True)

    history = model.fit(
        Xtr, {"regression": Yr_tr, "classification": Yd_tr},
        validation_data=(Xv, {"regression": Yr_v, "classification": Yd_v}),
        epochs=CFG["EPOCHS"],
        batch_size=CFG["BATCH"],
        callbacks=[cb, es],
        verbose=1
    )

    best_epoch = np.argmin(history.history["val_loss"]) + 1

    best = tf.keras.models.load_model(
        str(ckpt),
        custom_objects={
            "weighted_mse": weighted_mse(LOSS_W),
            "focal": focal()
        },
        compile=False
    )

    p_reg, p_cls = best.predict(Xv, batch_size=CFG["BATCH"])

    rmse = [np.sqrt(mean_squared_error(Yr_v[:,i], p_reg[:,i])) for i in range(4)]
    acc = [accuracy_score(Yd_v[:,i], (p_cls[:,i]>=0.5).astype(int)) for i in range(4)]

    # ---- SAVE REPORT ----
    report_path = OUT / "training_report.txt"
    with open(report_path, "w") as f:
        f.write(f"DOTUSDT Phase-6E Training Report\n")
        f.write(f"Best Epoch: {best_epoch}\n")
        f.write(f"Config: {json.dumps(CFG)}\n")
        f.write(f"Samples: total={N}, train={split}, val={N-split}\n\n")
        for i,h in enumerate(HORIZONS):
            f.write(f"{h} => RMSE={rmse[i]:.4f}, ACC={acc[i]:.4f}\n")
        f.write(f"\nModel saved: {ckpt}\n")
        f.write(f"Scaler saved: {OUT/'scaler_and_cols.pkl'}\n")

    print("\nREPORT SAVED:", report_path)

    joblib.dump({"scaler":scaler, "feature_cols":feats}, OUT/"scaler_and_cols.pkl")

if __name__ == "__main__":
    run()
