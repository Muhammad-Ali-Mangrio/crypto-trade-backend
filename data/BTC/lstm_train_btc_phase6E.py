"""
Phase-6E GRU Multi-horizon trainer for BTCUSDT (1h,6h,12h,24h)
- SEQ_LEN default: 64
- Weighted losses per horizon
- Saves model (H5 + SavedModel) & scaler/cols to models/BTCUSDT/BTCUSDT_phase6E/
- Optional ONNX export if tf2onnx is installed
"""
from pathlib import Path
import argparse
import logging
import json
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, accuracy_score
from typing import Tuple, List, Dict

# -----------------------
# Config / defaults
# -----------------------
DEFAULT_DATA_FILE = Path("datasets/processed/BTCUSDT/processed_phase4/BTCUSDT_phase4.parquet")
DEFAULT_OUT_DIR = Path("models/BTCUSDT/BTCUSDT_phase6E")

HORIZONS = ["1h", "6h", "12h", "24h"]
HORIZON_LOSS_WEIGHTS = np.array([1.6, 1.3, 1.0, 0.9], dtype=np.float32)

DEFAULT_CFG = {
    "SEQ_LEN": 64,
    "BATCH": 16,
    "UNITS1": 64,
    "UNITS2": 32,
    "EPOCHS": 45,
    "LR": 1e-4
}

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

# -----------------------
# Logging
# -----------------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


# -----------------------
# Data helpers
# -----------------------
def load_df(path: Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")
    logging.info("Loading data from %s", path)
    return pd.read_parquet(path)


def prepare_xy(df: pd.DataFrame, seq_len: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, StandardScaler, List[str]]:
    # Drop timestamp-like columns automatically
    tscols = [c for c in df.columns if "timestamp" in c.lower() or "open_time" in c.lower()]
    df = df.drop(columns=tscols, errors="ignore")

    target_pct_cols = [f"target_pct_{h}" for h in HORIZONS]
    dir_cols = [f"dir_{h}" for h in HORIZONS]

    feature_cols = [c for c in df.columns if c not in (target_pct_cols + dir_cols)]
    if len(feature_cols) == 0:
        raise ValueError("No feature columns found after removing target/dir cols")

    X_all = df[feature_cols].astype(np.float32).values
    Y_reg_all = df[target_pct_cols].astype(np.float32).values
    Y_dir_all = df[dir_cols].astype(np.float32).values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_all).astype(np.float32)

    Xs, Yreg, Ydir = [], [], []
    n = len(X_scaled)
    for i in range(n - seq_len):
        Xs.append(X_scaled[i:i+seq_len])
        Yreg.append(Y_reg_all[i+seq_len])
        Ydir.append(Y_dir_all[i+seq_len])

    Xs = np.array(Xs, dtype=np.float32)
    Yreg = np.array(Yreg, dtype=np.float32)
    Ydir = np.array(Ydir, dtype=np.float32)

    logging.info("Prepared sequences: X=%s, Yreg=%s, Ydir=%s", Xs.shape, Yreg.shape, Ydir.shape)
    return Xs, Yreg, Ydir, scaler, feature_cols


# -----------------------
# Custom losses
# -----------------------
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


def get_custom_objects(weights: np.ndarray) -> Dict[str, object]:
    """
    Return dict mapping all known alias names to the custom loss callables.
    This prevents Unknown loss function errors when loading .h5 models.
    """
    return {
        "loss": weighted_mse(weights),
        "regression_loss": weighted_mse(weights),
        "classification_loss": weighted_bce(weights),
        "weighted_mse": weighted_mse(weights),
        "weighted_bce": weighted_bce(weights),
    }


# -----------------------
# Model
# -----------------------
def build_model(n_features: int, n_horizons: int, units1: int, units2: int) -> tf.keras.Model:
    inp = tf.keras.Input(shape=(None, n_features), name="sequence_input")
    x = tf.keras.layers.GRU(units1, return_sequences=True, activation="tanh", name="gru1")(inp)
    x = tf.keras.layers.Dropout(0.25, name="dropout1")(x)
    x = tf.keras.layers.GRU(units2, activation="tanh", name="gru2")(x)
    x = tf.keras.layers.LayerNormalization(name="ln")(x)
    x = tf.keras.layers.Dense(64, activation="relu", name="dense1")(x)
    x = tf.keras.layers.Dropout(0.2, name="dropout2")(x)
    reg_out = tf.keras.layers.Dense(n_horizons, activation="linear", name="regression")(x)
    clf_out = tf.keras.layers.Dense(n_horizons, activation="sigmoid", name="classification")(x)

    model = tf.keras.Model(inputs=inp, outputs=[reg_out, clf_out], name="phase6E_gru_model")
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


# -----------------------
# Training / run
# -----------------------
def run(
    data_file: Path,
    out_dir: Path,
    cfg: dict,
    epochs: int,
    batch: int,
    save_onnx: bool = False
):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_df(data_file)
    X, Yreg, Ydir, scaler, feature_cols = prepare_xy(df, cfg["SEQ_LEN"])
    n = len(X)
    split = int(0.85 * n)

    Xtr, Xv = X[:split], X[split:]
    ytr_reg, yv_reg = Yreg[:split], Yreg[split:]
    ytr_dir, yv_dir = Ydir[:split], Ydir[split:]

    logging.info("Train shapes: X=%s, yreg=%s, ydir=%s", Xtr.shape, ytr_reg.shape, ytr_dir.shape)

    model = build_model(X.shape[2], len(HORIZONS), cfg["UNITS1"], cfg["UNITS2"])
    model.summary(print_fn=logging.info)

    ckpt_h5 = out_dir / "best_model.h5"
    savedmodel_dir = out_dir / "saved_model"
    report_file = out_dir / "training_report.txt"
    scaler_file = out_dir / "scaler_and_cols.pkl"
    meta_file = out_dir / "training_meta.json"

    callbacks = []
    callbacks.append(tf.keras.callbacks.ModelCheckpoint(str(ckpt_h5), monitor="val_loss", save_best_only=True, verbose=1))
    callbacks.append(tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True, verbose=1))
    callbacks.append(tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6, verbose=1))
    callbacks.append(tf.keras.callbacks.CSVLogger(str(out_dir / "training_log.csv")))
    callbacks.append(tf.keras.callbacks.TensorBoard(log_dir=str(out_dir / "tb_logs"), histogram_freq=1))

    train_ds = tf.data.Dataset.from_tensor_slices((Xtr, {"regression": ytr_reg, "classification": ytr_dir})) \
        .shuffle(2000) \
        .batch(batch) \
        .prefetch(tf.data.AUTOTUNE)

    val_ds = tf.data.Dataset.from_tensor_slices((Xv, {"regression": yv_reg, "classification": yv_dir})) \
        .batch(batch) \
        .prefetch(tf.data.AUTOTUNE)

    history = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks, verbose=1)

    # Save scaler & cols & meta
    joblib.dump({"scaler": scaler, "feature_cols": feature_cols, "seq_len": cfg["SEQ_LEN"]}, scaler_file)
    (out_dir / "cfg.json").write_text(json.dumps(cfg, indent=2))
    (out_dir / "horizon_weights.json").write_text(json.dumps(HORIZON_LOSS_WEIGHTS.tolist()))
    (out_dir / "horizons.json").write_text(json.dumps(HORIZONS))

    # Save final model in SavedModel format as well (best weights will be in best_model.h5)
    # When loading the best .h5 later we must pass custom_objects mapping (see get_custom_objects)
    try:
        # load best h5 to ensure we export the best weights
        custom_objs = get_custom_objects(HORIZON_LOSS_WEIGHTS)
        best = tf.keras.models.load_model(str(ckpt_h5), custom_objects=custom_objs)
        best.save(str(savedmodel_dir), include_optimizer=False)
        logging.info("SavedModel exported to %s", savedmodel_dir)
    except Exception as e:
        logging.warning("Could not export SavedModel: %s", e)

    # Evaluate on validation with the best model
    try:
        custom_objs = get_custom_objects(HORIZON_LOSS_WEIGHTS)
        best = tf.keras.models.load_model(str(ckpt_h5), custom_objects=custom_objs)
        preds = best.predict(Xv, batch_size=batch)
        pred_reg, pred_clf = preds[0], preds[1]

        rmse_list, acc_list = [], []
        for i in range(len(HORIZONS)):
            rmse = mean_squared_error(yv_reg[:, i], pred_reg[:, i], squared=False)
            acc = accuracy_score(yv_dir[:, i], (pred_clf[:, i] >= 0.5).astype(int))
            rmse_list.append(float(rmse)); acc_list.append(float(acc))

        report_lines = [
            "Phase-6E BTC Report",
            f"CFG: {cfg}",
            f"Samples total_seq={n}, train={len(Xtr)}, val={len(Xv)}"
        ]
        for i, h in enumerate(HORIZONS):
            report_lines.append(f"{h}: RMSE={rmse_list[i]:.6f}, ACC={acc_list[i]:.4f}")
        report_lines.append(f"Model saved (h5): {ckpt_h5}")
        report_lines.append(f"Scaler & cols saved: {scaler_file}")

        (report_file).write_text("\n".join(report_lines))
        logging.info("\n" + "\n".join(report_lines))
    except Exception as e:
        logging.exception("Failed to evaluate best model: %s", e)

    # Optional ONNX export
    if save_onnx:
        try:
            import tf2onnx
            import onnx
            onnx_path = out_dir / "model.onnx"
            # Convert savedmodel_dir if available else convert model directly
            model_to_convert = str(savedmodel_dir) if savedmodel_dir.exists() else str(ckpt_h5)
            # convert
            spec = (tf.TensorSpec((None, cfg["SEQ_LEN"], X.shape[2]), tf.float32, name="input"),)
            model_proto, external_tensor_storage = tf2onnx.convert.from_keras(
                best, input_signature=spec, opset=13
            )
            with open(onnx_path, "wb") as f:
                f.write(model_proto.SerializeToString())
            logging.info("ONNX exported to %s", onnx_path)
        except Exception as e:
            logging.warning("ONNX export skipped (tf2onnx missing or failed): %s", e)


# -----------------------
# CLI
# -----------------------
def cli():
    p = argparse.ArgumentParser(description="Train Phase-6E GRU multi-horizon model")
    p.add_argument("--data", type=Path, default=DEFAULT_DATA_FILE, help="Path to processed parquet dataset")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR, help="Output folder for models & artifacts")
    p.add_argument("--epochs", type=int, default=DEFAULT_CFG["EPOCHS"])
    p.add_argument("--batch", type=int, default=DEFAULT_CFG["BATCH"])
    p.add_argument("--seq_len", type=int, default=DEFAULT_CFG["SEQ_LEN"])
    p.add_argument("--units1", type=int, default=DEFAULT_CFG["UNITS1"])
    p.add_argument("--units2", type=int, default=DEFAULT_CFG["UNITS2"])
    p.add_argument("--lr", type=float, default=DEFAULT_CFG["LR"])
    p.add_argument("--save_onnx", action="store_true", help="Try to export ONNX (requires tf2onnx)")
    args = p.parse_args()

    cfg = {
        "SEQ_LEN": args.seq_len,
        "BATCH": args.batch,
        "UNITS1": args.units1,
        "UNITS2": args.units2,
        "EPOCHS": args.epochs,
        "LR": args.lr
    }

    run(data_file=args.data, out_dir=args.out, cfg=cfg, epochs=args.epochs, batch=args.batch, save_onnx=args.save_onnx)


if __name__ == "__main__":
    cli()
