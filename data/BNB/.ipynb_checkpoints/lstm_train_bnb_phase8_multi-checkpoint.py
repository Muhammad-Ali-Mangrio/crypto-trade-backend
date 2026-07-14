"""
Phase-8 Multi-Horizon Trainer — Binance Coin (BNBUSDT)
------------------------------------------------------
Trains 6h, 12h, and 24h horizon models using GRU multi-head architecture.

Outputs:
  models/BNBUSDT/BNBUSDT_phase8_multi/best_model.h5
  models/BNBUSDT/BNBUSDT_phase8_multi/scaler_and_cols.pkl
  models/BNBUSDT/BNBUSDT_phase8_multi/training_report.txt
  models/BNBUSDT/BNBUSDT_phase8_multi/training_history.csv
"""

import os
import traceback
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, accuracy_score

# ==== CONFIG ====
DATA_FILE = Path("datasets/processed/BNBUSDT/processed_phase8/BNBUSDT_phase8.parquet")
OUT_DIR = Path("models/BNBUSDT/BNBUSDT_phase8_multi")
OUT_DIR.mkdir(parents=True, exist_ok=True)

HORIZONS = ["6h", "12h", "24h"]
HORIZON_WEIGHTS = np.array([1.3, 1.0, 0.8], dtype=np.float32)

CFG = {
    "SEQ_LEN": 64,
    "BATCH": 8,
    "UNITS1": 64,
    "UNITS2": 32,
    "EPOCHS": 50,
    "LR": 1e-4
}

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)


# ==== DATA PREP ====
def load_df(path):
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    return pd.read_parquet(path)


def prepare_xy(df, seq_len):
    tscols = [c for c in df.columns if "timestamp" in c.lower() or "open_time" in c.lower()]
    df = df.drop(columns=tscols, errors="ignore")

    target_pct_cols = [f"target_pct_{h}" for h in HORIZONS]
    dir_cols = [f"dir_{h}" for h in HORIZONS]
    feature_cols = [c for c in df.columns if c not in (target_pct_cols + dir_cols)]

    X_all = df[feature_cols].astype(np.float32).values
    Y_reg_all = df[target_pct_cols].astype(np.float32).values
    Y_dir_all = df[dir_cols].astype(np.float32).values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_all).astype(np.float32)

    X_seq, Yreg, Ydir = [], [], []
    n = len(X_scaled)
    for i in range(n - seq_len):
        X_seq.append(X_scaled[i:i + seq_len])
        Yreg.append(Y_reg_all[i + seq_len])
        Ydir.append(Y_dir_all[i + seq_len])

    return np.array(X_seq), np.array(Yreg), np.array(Ydir), scaler, feature_cols


# ==== CUSTOM LOSSES ====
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


# ==== MODEL ====
def build_model(n_features, n_horizons, cfg):
    inp = tf.keras.Input(shape=(cfg["SEQ_LEN"], n_features))
    x = tf.keras.layers.GRU(cfg["UNITS1"], return_sequences=True, activation="tanh")(inp)
    x = tf.keras.layers.Dropout(0.25)(x)
    x = tf.keras.layers.GRU(cfg["UNITS2"], activation="tanh")(x)
    x = tf.keras.layers.LayerNormalization()(x)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.2)(x)

    reg = tf.keras.layers.Dense(n_horizons, activation="linear", name="regression")(x)
    clf = tf.keras.layers.Dense(n_horizons, activation="sigmoid", name="classification")(x)

    model = tf.keras.Model(inputs=inp, outputs=[reg, clf])
    opt = tf.keras.optimizers.Adam(learning_rate=cfg["LR"], clipnorm=1.0)

    model.compile(
        optimizer=opt,
        loss={
            "regression": weighted_mse(HORIZON_WEIGHTS),
            "classification": weighted_bce(HORIZON_WEIGHTS)
        },
        loss_weights={"regression": 1.0, "classification": 0.8},
        metrics={"classification": "accuracy"}
    )
    return model


# ==== TRAIN ====
def train(cfg):
    print(f"📘 Training Multi-Horizon Model | Config: {cfg}")

    df = load_df(DATA_FILE)
    X, Yreg, Ydir, scaler, feature_cols = prepare_xy(df, cfg["SEQ_LEN"])

    n = len(X)
    split = int(0.85 * n)
    Xtr, Xv = X[:split], X[split:]
    ytr_reg, yv_reg = Yreg[:split], Yreg[split:]
    ytr_dir, yv_dir = Ydir[:split], Ydir[split:]

    train_ds = tf.data.Dataset.from_tensor_slices(
        (Xtr, {"regression": ytr_reg, "classification": ytr_dir})
    ).shuffle(2000).batch(cfg["BATCH"]).prefetch(tf.data.AUTOTUNE)

    val_ds = tf.data.Dataset.from_tensor_slices(
        (Xv, {"regression": yv_reg, "classification": yv_dir})
    ).batch(cfg["BATCH"]).prefetch(tf.data.AUTOTUNE)

    model = build_model(X.shape[2], len(HORIZONS), cfg)

    ckpt = OUT_DIR / "best_model.h5"
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(str(ckpt), monitor="val_loss", save_best_only=True, verbose=1),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6, verbose=1)
    ]

    hist = model.fit(train_ds, validation_data=val_ds, epochs=cfg["EPOCHS"], callbacks=callbacks, verbose=1)

    pd.DataFrame(hist.history).to_csv(OUT_DIR / "training_history.csv", index=False)
    joblib.dump({"scaler": scaler, "feature_cols": feature_cols, "seq_len": cfg["SEQ_LEN"]},
                OUT_DIR / "scaler_and_cols.pkl")

    # Reload best model for evaluation
    best = tf.keras.models.load_model(
        str(ckpt),
        custom_objects={
            "loss": weighted_mse(HORIZON_WEIGHTS),
            "weighted_mse": weighted_mse(HORIZON_WEIGHTS),
            "weighted_bce": weighted_bce(HORIZON_WEIGHTS)
        }
    )

    preds = best.predict(Xv, verbose=0)
    pred_reg, pred_clf = preds[0], preds[1]

    rmse_list, acc_list = [], []
    for i, h in enumerate(HORIZONS):
        rmse = mean_squared_error(yv_reg[:, i], pred_reg[:, i], squared=False)
        acc = accuracy_score(yv_dir[:, i], (pred_clf[:, i] >= 0.5).astype(int))
        rmse_list.append(rmse)
        acc_list.append(acc)

    report = [
        "Phase-8 Multi-Horizon training report (BNB)",
        f"Config: {cfg}",
        f"Data samples: total_seq={n}, train={len(Xtr)}, val={len(Xv)}\n",
        "Per-horizon validation metrics:"
    ]
    for i, h in enumerate(HORIZONS):
        report.append(f"{h}: RMSE={rmse_list[i]:.6f}, DIR_ACC={acc_list[i]:.4f}")
    report.append(f"\nBest model saved: {ckpt}")

    (OUT_DIR / "training_report.txt").write_text("\n".join(report))
    print("\n✅ Training finished. Report:\n" + "\n".join(report))


# ==== ENTRY ====
if __name__ == "__main__":
    try:
        train(CFG)
    except tf.errors.ResourceExhaustedError:
        print("⚠️ OOM — retrying with smaller config...")
        fallback = CFG.copy()
        fallback.update({"SEQ_LEN": 48, "BATCH": 4, "UNITS1": 48, "UNITS2": 24})
        train(fallback)
    except Exception:
        traceback.print_exc()
