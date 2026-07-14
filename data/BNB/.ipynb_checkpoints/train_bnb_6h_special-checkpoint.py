"""
Dedicated 6h model — BNBUSDT (CNN + BiLSTM, focal loss)
Saves:
 - models/BNBUSDT/BNBUSDT_6h_special/best_model.h5
 - models/BNBUSDT/BNBUSDT_6h_special/scaler_and_cols.pkl
 - models/BNBUSDT/BNBUSDT_6h_special/training_history.csv
 - models/BNBUSDT/BNBUSDT_6h_special/training_report.txt
Usage:
    python -m data.BNB.train_bnb_6h_special
"""
import os
import traceback
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers, callbacks
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, mean_squared_error
from sklearn.model_selection import train_test_split

# -----------------------
# Config
# -----------------------
SYMBOL = "BNBUSDT"
DATA_FILE = Path(f"datasets/processed/{SYMBOL}/processed_phase6E_multi/{SYMBOL}_phase6E_multi_targets.parquet")
OUT_DIR = Path(f"models/{SYMBOL}/{SYMBOL}_6h_special")
OUT_DIR.mkdir(parents=True, exist_ok=True)

CFG = {
    "SEQ_LEN": int(os.environ.get("SEQ_LEN", 16)),   # short sequence for short-horizon signal
    "BATCH": int(os.environ.get("BATCH", 64)),
    "EPOCHS": int(os.environ.get("EPOCHS", 120)),
    "LR": float(os.environ.get("LR", 3e-4)),
    "L2": float(os.environ.get("L2", 1e-5)),
    "DROPOUT": float(os.environ.get("DROPOUT", 0.25)),
    "FILT": int(os.environ.get("FILT", 64)),
    "LSTM1": int(os.environ.get("LSTM1", 128)),
    "LSTM2": int(os.environ.get("LSTM2", 64)),
    "FOLD_VAL": float(os.environ.get("FOLD_VAL", 0.15)),  # proportion for validation
    # focal loss params
    "FOCAL_ALPHA": float(os.environ.get("FOCAL_ALPHA", 0.75)),
    "FOCAL_GAMMA": float(os.environ.get("FOCAL_GAMMA", 2.0)),
    # random seed
    "SEED": 42
}

np.random.seed(CFG["SEED"])
tf.random.set_seed(CFG["SEED"])


# -----------------------
# Helpers: focal loss
# -----------------------
def binary_focal_loss(alpha=0.5, gamma=2.0):
    # returns a callable loss function for binary classification
    def loss(y_true, y_pred):
        eps = 1e-7
        y_pred = tf.clip_by_value(y_pred, eps, 1.0 - eps)
        p_t = tf.where(tf.equal(y_true, 1.0), y_pred, 1 - y_pred)
        alpha_factor = tf.where(tf.equal(y_true, 1.0), alpha, 1 - alpha)
        focal_weight = alpha_factor * tf.pow(1.0 - p_t, gamma)
        bce = -(y_true * tf.math.log(y_pred) + (1.0 - y_true) * tf.math.log(1.0 - y_pred))
        return tf.reduce_mean(focal_weight * bce)
    return loss


# -----------------------
# Load & prepare dataset
# -----------------------
def load_and_prepare(path=DATA_FILE, seq_len=CFG["SEQ_LEN"], val_frac=CFG["FOLD_VAL"]):
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Create features first (phase6E_multi targets).")

    df = pd.read_parquet(path)
    # drop timestamps
    tscols = [c for c in df.columns if "timestamp" in c.lower() or "date" in c.lower() or "open_time" in c.lower()]
    df = df.drop(columns=tscols, errors="ignore")

    # target columns expected in phase6E_multi targets
    reg_col = "future_return_6h"
    cls_col = "direction_6h"
    if reg_col not in df.columns or cls_col not in df.columns:
        raise KeyError(f"Missing required targets: {reg_col} / {cls_col}")

    # feature selection: numeric columns only and drop other horizon targets
    drop_targets = [c for c in df.columns if c.startswith("future_return_") or c.startswith("direction_")]
    feature_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c not in drop_targets]
    if len(feature_cols) == 0:
        raise RuntimeError("No numeric features found. Inspect dataset.")

    # remove rows with NaNs in target
    df = df.dropna(subset=[reg_col, cls_col]).reset_index(drop=True)

    # train/val split (time-aware if index order matters). We'll do non-shuffle split to preserve time order.
    n = len(df)
    split_idx = int((1.0 - val_frac) * n)
    df_train = df.iloc[:split_idx].reset_index(drop=True)
    df_val = df.iloc[split_idx:].reset_index(drop=True)

    # scale features (fit on train only)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(df_train[feature_cols].astype(np.float32))
    X_val = scaler.transform(df_val[feature_cols].astype(np.float32))

    # build sequences (sliding windows) for each row -> sequence length = seq_len
    def make_sequences(X_all, series_reg, series_cls):
        Xs, Yr, Yc = [], [], []
        nrows = len(X_all)
        for i in range(nrows - seq_len):
            Xs.append(X_all[i:i+seq_len])
            Yr.append(series_reg[i+seq_len])
            Yc.append(series_cls[i+seq_len])
        return np.array(Xs, dtype=np.float32), np.array(Yr, dtype=np.float32), np.array(Yc, dtype=np.float32)

    seq_train_X, seq_train_reg, seq_train_cls = make_sequences(X_train, df_train[reg_col].values, df_train[cls_col].values)
    seq_val_X, seq_val_reg, seq_val_cls = make_sequences(X_val, df_val[reg_col].values, df_val[cls_col].values)

    # If sequences are too few, warn
    if len(seq_train_X) < 10 or len(seq_val_X) < 10:
        print("⚠️ Warning: small number of sequence windows; consider decreasing SEQ_LEN or using more data.")

    meta = {"scaler": scaler, "feature_cols": feature_cols, "seq_len": seq_len}
    return seq_train_X, seq_train_reg, seq_train_cls, seq_val_X, seq_val_reg, seq_val_cls, meta


# -----------------------
# Model builder
# -----------------------
def build_model(n_features, seq_len, cfg=CFG):
    inp = layers.Input(shape=(seq_len, n_features), name="input_seq")

    # small conv stack to capture local patterns
    x = layers.Conv1D(cfg["FILT"], kernel_size=3, padding="same", activation="relu",
                      kernel_regularizer=regularizers.l2(cfg["L2"]))(inp)
    x = layers.Conv1D(cfg["FILT"], kernel_size=3, padding="same", activation="relu",
                      kernel_regularizer=regularizers.l2(cfg["L2"]))(x)
    x = layers.LayerNormalization()(x)
    x = layers.SpatialDropout1D(cfg["DROPOUT"])(x)

    # BiLSTM encoder
    x = layers.Bidirectional(layers.LSTM(cfg["LSTM1"], return_sequences=True, dropout=cfg["DROPOUT"])) (x)
    x = layers.Bidirectional(layers.LSTM(cfg["LSTM2"], return_sequences=False, dropout=cfg["DROPOUT"])) (x)

    # dense head
    x = layers.Dense(128, activation="relu", kernel_regularizer=regularizers.l2(cfg["L2"])) (x)
    x = layers.Dropout(cfg["DROPOUT"])(x)
    x = layers.Dense(64, activation="relu", kernel_regularizer=regularizers.l2(cfg["L2"])) (x)
    x = layers.Dropout(cfg["DROPOUT"])(x)

    # outputs
    reg_out = layers.Dense(1, activation="linear", name="regression")(x)            # future_return_6h
    cls_out = layers.Dense(1, activation="sigmoid", name="classification")(x)      # direction_6h

    model = keras.Model(inputs=inp, outputs=[reg_out, cls_out], name="bnb_6h_special")
    return model


# -----------------------
# Train runner
# -----------------------
def run():
    try:
        print("Loading & preparing data...")
        Xtr, ytr_reg, ytr_cls, Xv, yv_reg, yv_cls, meta = load_and_prepare()

        print(f"Train windows: {len(Xtr)}, Val windows: {len(Xv)}")
        n_feat = Xtr.shape[2]
        seq_len = Xtr.shape[1]

        model = build_model(n_feat, seq_len)
        model.summary()

        # compile with focal loss for classification
        focal = binary_focal_loss(alpha=CFG["FOCAL_ALPHA"], gamma=CFG["FOCAL_GAMMA"])
        optimizer = keras.optimizers.Adam(learning_rate=CFG["LR"])
        model.compile(
            optimizer=optimizer,
            loss={"regression": "mse", "classification": focal},
            loss_weights={"regression": 1.0, "classification": 1.0},
            metrics={"classification": "accuracy"}
        )

        # Callbacks
        ckpt = OUT_DIR / "best_model.h5"
        cb = [
            callbacks.ModelCheckpoint(str(ckpt), monitor="val_loss", save_best_only=True, verbose=1),
            callbacks.EarlyStopping(monitor="val_loss", patience=12, restore_best_weights=True, verbose=1),
            callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-6, verbose=1)
        ]

        # dataset pipelines
        train_ds = tf.data.Dataset.from_tensor_slices(
            (Xtr, {"regression": ytr_reg, "classification": ytr_cls})
        ).shuffle(3000, seed=CFG["SEED"]).batch(CFG["BATCH"]).prefetch(tf.data.AUTOTUNE)

        val_ds = tf.data.Dataset.from_tensor_slices(
            (Xv, {"regression": yv_reg, "classification": yv_cls})
        ).batch(CFG["BATCH"]).prefetch(tf.data.AUTOTUNE)

        # fit
        hist = model.fit(train_ds, validation_data=val_ds, epochs=CFG["EPOCHS"], callbacks=cb, verbose=1)

        # save history
        pd.DataFrame(hist.history).to_csv(OUT_DIR / "training_history.csv", index=False)

        # save scaler & feature list & seq_len
        joblib.dump(meta, OUT_DIR / "scaler_and_cols.pkl")
        print("Saved scaler_and_cols.pkl ->", OUT_DIR / "scaler_and_cols.pkl")

        # load best model for evaluation
        best = keras.models.load_model(str(ckpt), custom_objects={"loss": focal} )
        # NOTE: when loading the model that uses a custom callable loss, Keras may expect it in custom_objects.
        # To avoid issues you can re-create the loss fn again on load as we've done here.
        preds = best.predict(Xv, verbose=0)
        pred_reg = preds[0].flatten()
        pred_cls = preds[1].flatten()

        # metrics
        rmse = mean_squared_error(yv_reg, pred_reg, squared=False)
        acc = accuracy_score(yv_cls, (pred_cls >= 0.5).astype(int))

        # best epoch detection from history
        hist_df = pd.DataFrame(hist.history)
        if "val_loss" in hist_df.columns:
            best_epoch = int(hist_df["val_loss"].idxmin()) + 1
        else:
            best_epoch = None

        lines = [
            "BNBUSDT — Dedicated 6h model (specialized)",
            f"Config: {CFG}",
            f"Train windows: {len(Xtr)}, Val windows: {len(Xv)}",
            f"Best epoch (by val_loss): {best_epoch}",
            f"6h RMSE = {rmse:.6f}",
            f"6h DIR_ACC = {acc:.4f}",
            f"Saved model: {ckpt}",
        ]
        (OUT_DIR / "training_report.txt").write_text("\n".join(lines))
        print("\n" + "\n".join(lines))

    except Exception:
        print("❌ Training failed:")
        traceback.print_exc()
        raise


if __name__ == "__main__":
    run()
