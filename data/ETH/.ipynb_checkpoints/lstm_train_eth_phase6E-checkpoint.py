#!/usr/bin/env python3
"""
Train Phase-6E GRU multi-horizon model for ETHUSDT (tuned for moderate-high volatility)
"""
from pathlib import Path
import json
import logging
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, accuracy_score

# Config
COIN = "ETHUSDT"
DATA_FILE = Path(f"datasets/processed/{COIN}/processed_phase4/{COIN}_phase4.parquet")
OUT_DIR = Path(f"models/{COIN}/{COIN}_phase6E")
OUT_DIR.mkdir(parents=True, exist_ok=True)

HORIZONS = ["1h","6h","12h","24h"]
HORIZON_LOSS_WEIGHTS = np.array([1.6,1.3,1.0,0.9], dtype=np.float32)

CFG = {
    "SEQ_LEN": 64,
    "BATCH": 12,
    "UNITS1": 80,
    "UNITS2": 40,
    "EPOCHS": 50,
    "LR": 1e-4,
}

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)
logging.basicConfig(level=logging.INFO)

# Helpers
def load_df(path):
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_parquet(path)

def prepare_xy(df, seq_len):
    tscols = [c for c in df.columns if "timestamp" in c.lower() or "open_time" in c.lower()]
    df = df.drop(columns=tscols, errors="ignore")
    reg_cols = [f"target_pct_{h}" for h in HORIZONS]
    cls_cols = [f"dir_{h}" for h in HORIZONS]
    feat_cols = [c for c in df.columns if c not in (reg_cols + cls_cols)]
    X_all = df[feat_cols].astype(np.float32).values
    Y_reg = df[reg_cols].astype(np.float32).values
    Y_cls = df[cls_cols].astype(np.float32).values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_all).astype(np.float32)
    Xs, Yr, Yd = [], [], []
    n = len(X_scaled)
    for i in range(n - seq_len):
        Xs.append(X_scaled[i:i+seq_len])
        Yr.append(Y_reg[i+seq_len])
        Yd.append(Y_cls[i+seq_len])
    return np.array(Xs), np.array(Yr), np.array(Yd), scaler, feat_cols

# Custom losses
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
        y_pred = tf.clip_by_value(y_pred, eps, 1.0 - eps)
        per = -(y_true * tf.math.log(y_pred) + (1 - y_true) * tf.math.log(1 - y_pred))
        return tf.reduce_mean(per * w)
    return loss

def get_custom_objects(weights):
    return {
        "loss": weighted_mse(weights),
        "regression_loss": weighted_mse(weights),
        "classification_loss": weighted_bce(weights),
        "weighted_mse": weighted_mse(weights),
        "weighted_bce": weighted_bce(weights),
    }

# Model builder
def build_model(n_features, n_horizons, units1, units2, lr):
    inp = tf.keras.Input(shape=(None, n_features))
    x = tf.keras.layers.GRU(units1, return_sequences=True, activation="tanh")(inp)
    x = tf.keras.layers.Dropout(0.25)(x)
    x = tf.keras.layers.GRU(units2, activation="tanh")(x)
    x = tf.keras.layers.LayerNormalization()(x)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    reg_out = tf.keras.layers.Dense(n_horizons, activation="linear", name="regression")(x)
    cls_out = tf.keras.layers.Dense(n_horizons, activation="sigmoid", name="classification")(x)
    model = tf.keras.Model(inputs=inp, outputs=[reg_out, cls_out])
    opt = tf.keras.optimizers.Adam(learning_rate=lr, clipnorm=1.0)
    model.compile(
        optimizer=opt,
        loss={
            "regression": weighted_mse(HORIZON_LOSS_WEIGHTS),
            "classification": weighted_bce(HORIZON_LOSS_WEIGHTS)
        },
        loss_weights={"regression": 1.0, "classification": 0.8},
        metrics={"classification": "accuracy"}
    )
    return model

# Train
def run():
    logging.info("Loading data: %s", DATA_FILE)
    df = load_df(DATA_FILE)
    X, Yreg, Ycls, scaler, feat_cols = prepare_xy(df, CFG["SEQ_LEN"])
    split = int(0.85 * len(X))
    Xtr, Xv = X[:split], X[split:]
    ytr_reg, yv_reg = Yreg[:split], Yreg[split:]
    ytr_cls, yv_cls = Ycls[:split], Ycls[split:]
    model = build_model(X.shape[2], len(HORIZONS), CFG["UNITS1"], CFG["UNITS2"], CFG["LR"])
    model.summary(print_fn=logging.info)
    ckpt = OUT_DIR / "best_model.h5"
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(str(ckpt), save_best_only=True, monitor="val_loss", verbose=1),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6, verbose=1),
    ]
    train_ds = tf.data.Dataset.from_tensor_slices((Xtr, {"regression": ytr_reg, "classification": ytr_cls})) \
        .shuffle(2000).batch(CFG["BATCH"]).prefetch(tf.data.AUTOTUNE)
    val_ds = tf.data.Dataset.from_tensor_slices((Xv, {"regression": yv_reg, "classification": yv_cls})) \
        .batch(CFG["BATCH"]).prefetch(tf.data.AUTOTUNE)
    history = model.fit(train_ds, validation_data=val_ds, epochs=CFG["EPOCHS"], callbacks=callbacks, verbose=1)
    # save artifacts
    joblib.dump({"scaler": scaler, "feature_cols": feat_cols, "seq_len": CFG["SEQ_LEN"]}, OUT_DIR / "scaler_and_cols.pkl")
    (OUT_DIR / "cfg.json").write_text(json.dumps(CFG, indent=2))
    # export best model (load with custom objects)
    try:
        custom = get_custom_objects(HORIZON_LOSS_WEIGHTS)
        best = tf.keras.models.load_model(str(ckpt), custom_objects=custom)
        best.save(str(OUT_DIR / "saved_model"), include_optimizer=False)
    except Exception as e:
        logging.warning("SavedModel export failed: %s", e)
    # evaluate with best model
    try:
        custom = get_custom_objects(HORIZON_LOSS_WEIGHTS)
        best = tf.keras.models.load_model(str(ckpt), custom_objects=custom)
        preds = best.predict(Xv, batch_size=CFG["BATCH"])
        reg_pred, cls_pred = preds[0], preds[1]
        rmse_list = [float(np.sqrt(mean_squared_error(yv_reg[:, i], reg_pred[:, i]))) for i in range(len(HORIZONS))]
        acc_list = [float(accuracy_score(yv_cls[:, i], (cls_pred[:, i] >= 0.5).astype(int))) for i in range(len(HORIZONS))]
        lines = [f"Phase-6E {COIN} Report", f"CFG: {CFG}", f"Samples: total={len(X)}, train={len(Xtr)}, val={len(Xv)}"]
        for i,h in enumerate(HORIZONS):
            lines.append(f"{h}: RMSE={rmse_list[i]:.6f}, ACC={acc_list[i]:.4f}")
        lines.append(f"Model saved (h5): {ckpt}")
        (OUT_DIR / "training_report.txt").write_text("\n".join(lines))
        logging.info("\n" + "\n".join(lines))
    except Exception as e:
        logging.exception("Evaluation failed: %s", e)

if __name__ == "__main__":
    run()
