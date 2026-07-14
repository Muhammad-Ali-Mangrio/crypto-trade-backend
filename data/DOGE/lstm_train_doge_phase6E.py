#!/usr/bin/env python3
"""
train_doge_phase6E.py
Phase-6E GRU multi-horizon trainer tuned for DOGEUSDT (high volatility)
Saves to: models/DOGEUSDT/DOGEUSDT_phase6E/
"""
from pathlib import Path
import json, logging
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, accuracy_score
from typing import Tuple, List

COIN = "DOGEUSDT"
DEFAULT_DATA = Path(f"datasets/processed/{COIN}/processed_phase4/{COIN}_phase4.parquet")
OUT_DIR = Path(f"models/{COIN}/{COIN}_phase6E")
OUT_DIR.mkdir(parents=True, exist_ok=True)

HORIZONS = ["1h", "6h", "12h", "24h"]
HORIZON_LOSS_WEIGHTS = np.array([1.6, 1.3, 1.0, 0.9], dtype=np.float32)

# DOGE-tuned config
DEFAULT_CFG = {
    "SEQ_LEN": 72,
    "BATCH": 8,
    "UNITS1": 96,
    "UNITS2": 48,
    "EPOCHS": 60,
    "LR": 0.00012
}

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def load_df(path: Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")
    logging.info("Loading data from %s", path)
    return pd.read_parquet(path)


def prepare_xy(df: pd.DataFrame, seq_len: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, StandardScaler, List[str]]:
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

    Xs, Yreg, Ydir = [], [], []
    n = len(X_scaled)
    for i in range(n - seq_len):
        Xs.append(X_scaled[i:i + seq_len])
        Yreg.append(Y_reg_all[i + seq_len])
        Ydir.append(Y_dir_all[i + seq_len])

    return np.array(Xs), np.array(Yreg), np.array(Ydir), scaler, feature_cols


def weighted_mse(weights: np.ndarray):
    w = tf.constant(weights.reshape((1, -1)), dtype=tf.float32)
    def loss(y_true, y_pred):
        per = tf.math.squared_difference(y_true, y_pred)
        weighted = per * w
        return tf.reduce_mean(weighted)
    return loss


def weighted_bce(weights: np.ndarray):
    w = tf.constant(weights.reshape((1, -1)), dtype=tf.float32)
    def loss(y_true, y_pred):
        eps = 1e-7
        y_pred = tf.clip_by_value(y_pred, eps, 1.0 - eps)
        per = -(y_true * tf.math.log(y_pred) + (1 - y_true) * tf.math.log(1 - y_pred))
        weighted = per * w
        return tf.reduce_mean(weighted)
    return loss


def get_custom_objects(weights: np.ndarray):
    return {
        "loss": weighted_mse(weights),
        "regression_loss": weighted_mse(weights),
        "classification_loss": weighted_bce(weights),
        "weighted_mse": weighted_mse(weights),
        "weighted_bce": weighted_bce(weights),
    }


def build_model(n_features: int, n_horizons: int, units1: int, units2: int) -> tf.keras.Model:
    inp = tf.keras.Input(shape=(None, n_features), name="sequence_input")
    x = tf.keras.layers.GRU(units1, return_sequences=True, activation="tanh")(inp)
    x = tf.keras.layers.Dropout(0.25)(x)
    x = tf.keras.layers.GRU(units2, activation="tanh")(x)
    x = tf.keras.layers.LayerNormalization()(x)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.2)(x)

    reg_out = tf.keras.layers.Dense(n_horizons, activation="linear", name="regression")(x)
    clf_out = tf.keras.layers.Dense(n_horizons, activation="sigmoid", name="classification")(x)

    model = tf.keras.Model(inputs=inp, outputs=[reg_out, clf_out], name=f"{COIN}_phase6E_gru")
    opt = tf.keras.optimizers.Adam(learning_rate=DEFAULT_CFG["LR"], clipnorm=1.0)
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


def evaluate_model(best, Xv, yv_reg, yv_dir, batch):
    preds = best.predict(Xv, batch_size=batch, verbose=0)
    pred_reg, pred_clf = preds[0], preds[1]
    rmse_list, acc_list = [], []
    for i in range(len(HORIZONS)):
        rmse = mean_squared_error(yv_reg[:, i], pred_reg[:, i], squared=False)
        acc = accuracy_score(yv_dir[:, i], (pred_clf[:, i] >= 0.5).astype(int))
        rmse_list.append(float(rmse))
        acc_list.append(float(acc))
    return rmse_list, acc_list


def run(cfg=DEFAULT_CFG, data_file=DEFAULT_DATA, out_dir=OUT_DIR, save_onnx=False):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = load_df(data_file)
    X, Yreg, Ydir, scaler, feature_cols = prepare_xy(df, cfg["SEQ_LEN"])
    n = len(X)
    split = int(0.85 * n)
    Xtr, Xv = X[:split], X[split:]
    ytr_reg, yv_reg = Yreg[:split], Yreg[split:]
    ytr_dir, yv_dir = Ydir[:split], Ydir[split:]

    logging.info("Build model with cfg: %s", cfg)
    model = build_model(X.shape[2], len(HORIZONS), cfg["UNITS1"], cfg["UNITS2"])
    model.summary(print_fn=logging.info)

    ckpt_h5 = out_dir / "best_model.h5"
    savedmodel_dir = out_dir / "saved_model"

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(str(ckpt_h5), monitor="val_loss", save_best_only=True, verbose=1),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6, verbose=1),
        tf.keras.callbacks.CSVLogger(str(out_dir / "training_log.csv"))
    ]

    train_ds = tf.data.Dataset.from_tensor_slices((Xtr, {"regression": ytr_reg, "classification": ytr_dir})) \
        .shuffle(2000).batch(cfg["BATCH"]).prefetch(tf.data.AUTOTUNE)
    val_ds = tf.data.Dataset.from_tensor_slices((Xv, {"regression": yv_reg, "classification": yv_dir})) \
        .batch(cfg["BATCH"]).prefetch(tf.data.AUTOTUNE)

    history = model.fit(train_ds, validation_data=val_ds, epochs=cfg["EPOCHS"], callbacks=callbacks, verbose=1)

    joblib.dump({"scaler": scaler, "feature_cols": feature_cols, "seq_len": cfg["SEQ_LEN"]}, out_dir / "scaler_and_cols.pkl")
    (out_dir / "cfg.json").write_text(json.dumps(cfg, indent=2))

    # export best h5 -> savedmodel
    try:
        best = tf.keras.models.load_model(str(ckpt_h5), custom_objects=get_custom_objects(HORIZON_LOSS_WEIGHTS))
        best.save(str(savedmodel_dir), include_optimizer=False)
    except Exception as e:
        logging.warning("SavedModel export failed: %s", e)

    # evaluate best
    try:
        best = tf.keras.models.load_model(str(ckpt_h5), custom_objects=get_custom_objects(HORIZON_LOSS_WEIGHTS))
        rmse_list, acc_list = evaluate_model(best, Xv, yv_reg, yv_dir, cfg["BATCH"])
        report = [
            f"Phase-6E {COIN} Report",
            f"CFG: {cfg}",
            f"Samples: total_seq={n}, train={len(Xtr)}, val={len(Xv)}"
        ]
        for i, h in enumerate(HORIZONS):
            report.append(f"{h}: RMSE={rmse_list[i]:.6f}, ACC={acc_list[i]:.4f}")
        report.append(f"Model saved (h5): {ckpt_h5}")
        (out_dir / "training_report.txt").write_text("\n".join(report))
        logging.info("\n" + "\n".join(report))
    except Exception as e:
        logging.exception("Evaluation failed: %s", e)


if __name__ == "__main__":
    run()
