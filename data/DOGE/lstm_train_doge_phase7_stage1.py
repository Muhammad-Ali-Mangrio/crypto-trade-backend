# data/lstm_train_doge_phase7_stage1.py
"""
Stage-1 trainer — short-term GRU specialized for 1-hour direction/confidence.
Saves:
 - models/DOGEUSDT_phase7_stage1/best_model.h5
 - models/DOGEUSDT_phase7_stage1/scaler_and_cols.pkl
 - models/DOGEUSDT_phase7_stage1/training_history.csv
"""
import os, traceback
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, mean_squared_error

# Config
DEFAULT_SEQ = 32        # ~8 hours lookback in 15m steps
DEFAULT_BATCH = 8
DEFAULT_UNITS1 = 32
DEFAULT_UNITS2 = 16
DEFAULT_EPOCHS = 20

HORIZON = "1h"          # stage-1 focuses on 1h
SYMBOL = "DOGEUSDT"

# Dataset candidates (fallback order)
DATA_CANDIDATES = [
    Path("datasets/processed/DOGEUSDT/processed_phase6E") / f"{SYMBOL}_phase6E.parquet",
    Path("datasets/processed/DOGEUSDT/processed_phase6C") / f"{SYMBOL}_phase6C.parquet",
    Path("datasets/processed/DOGEUSDT/processed_phase5") / f"{SYMBOL}_phase5.parquet",
    Path("datasets/processed/DOGEUSDT/processed_phase4") / f"{SYMBOL}_phase4.parquet",
    Path("datasets/processed/DOGEUSDT/processed_phase2") / f"{SYMBOL}_phase2.parquet",
]

OUT_DIR = Path(f"models/{SYMBOL}/{SYMBOL}_phase7_stage1")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def find_dataset():
    for p in DATA_CANDIDATES:
        if p.exists():
            print("Using dataset:", p)
            return p
    raise FileNotFoundError("No suitable phase dataset found. Run earlier phases (phase4/5/6) first.")


def load_df(path):
    df = pd.read_parquet(path)
    return df


def prepare_xy(df, seq_len=DEFAULT_SEQ):
    # drop timestamp-like columns
    tscols = [c for c in df.columns if "timestamp" in c.lower() or "open_time" in c.lower() or c.lower()=="date"]
    df_num = df.drop(columns=tscols, errors="ignore").copy()

    # required target columns: percent change & dir
    tgt_pct = f"target_pct_{HORIZON}"
    tgt_dir = f"dir_{HORIZON}"
    if tgt_pct not in df_num.columns or tgt_dir not in df_num.columns:
        raise RuntimeError(f"Missing required columns: {tgt_pct} or {tgt_dir} in dataset.")

    feature_cols = [c for c in df_num.columns if c not in (tgt_pct, tgt_dir)]
    X_all = df_num[feature_cols].astype(np.float32).values
    Y_reg_all = df_num[[tgt_pct]].astype(np.float32).values.flatten()   # shape (N,)
    Y_dir_all = df_num[[tgt_dir]].astype(np.float32).values.flatten()

    if len(X_all) <= seq_len:
        return None, None, None, None, None

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X_all).astype(np.float32)

    X_seq, y_reg, y_dir = [], [], []
    for i in range(len(Xs) - seq_len):
        X_seq.append(Xs[i:i+seq_len])
        y_reg.append(Y_reg_all[i+seq_len])   # target at seq end
        y_dir.append(Y_dir_all[i+seq_len])

    X_seq = np.array(X_seq, dtype=np.float32)
    y_reg = np.array(y_reg, dtype=np.float32)
    y_dir = np.array(y_dir, dtype=np.float32)

    return X_seq, y_reg, y_dir, scaler, feature_cols


def build_model(n_features, units1=DEFAULT_UNITS1, units2=DEFAULT_UNITS2):
    inp = tf.keras.Input(shape=(None, n_features), name="input_seq")
    x = tf.keras.layers.GRU(units1, return_sequences=True, activation="tanh")(inp)
    x = tf.keras.layers.Dropout(0.15)(x)
    x = tf.keras.layers.GRU(units2, activation="tanh")(x)
    x = tf.keras.layers.Dropout(0.15)(x)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.12)(x)

    reg = tf.keras.layers.Dense(1, activation="linear", name="regression")(x)
    clf = tf.keras.layers.Dense(1, activation="sigmoid", name="classification")(x)

    model = tf.keras.Model(inputs=inp, outputs=[reg, clf])
    opt = tf.keras.optimizers.Adam(learning_rate=1e-4)
    model.compile(optimizer=opt,
                  loss={"regression":"mse", "classification":"binary_crossentropy"},
                  loss_weights={"regression":1.0, "classification":0.8},
                  metrics={"classification":"accuracy"})
    return model


def run(seq_len=DEFAULT_SEQ, batch=DEFAULT_BATCH, units1=DEFAULT_UNITS1, units2=DEFAULT_UNITS2, epochs=DEFAULT_EPOCHS):
    data_path = find_dataset()
    df = load_df(data_path)
    X, yreg, ydir, scaler, feature_cols = prepare_xy(df, seq_len=seq_len)
    if X is None:
        raise RuntimeError(f"Not enough rows to form sequences with seq_len={seq_len}")

    n = len(X)
    split = int((1 - 0.15) * n)
    Xtr, Xv = X[:split], X[split:]
    ytr_reg, yv_reg = yreg[:split], yreg[split:]
    ytr_dir, yv_dir = ydir[:split], ydir[split:]

    print("Shapes ->", Xtr.shape, Xv.shape)

    train_ds = tf.data.Dataset.from_tensor_slices((Xtr, {"regression": ytr_reg, "classification": ytr_dir}))
    train_ds = train_ds.shuffle(2000).batch(batch).prefetch(tf.data.AUTOTUNE)
    val_ds = tf.data.Dataset.from_tensor_slices((Xv, {"regression": yv_reg, "classification": yv_dir})).batch(batch).prefetch(tf.data.AUTOTUNE)

    model = build_model(X.shape[2], units1=units1, units2=units2)
    ckpt = OUT_DIR / "best_model.h5"
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(str(ckpt), monitor="val_loss", save_best_only=True, verbose=1),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1),
    ]

    hist = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks, verbose=1)
    # save artifacts
    joblib.dump({"scaler": scaler, "feature_cols": feature_cols, "seq_len": seq_len}, OUT_DIR / "scaler_and_cols.pkl")
    pd.DataFrame(hist.history).to_csv(OUT_DIR / "training_history.csv", index=False)

    # evaluate
    best = tf.keras.models.load_model(str(ckpt))
    preds = best.predict(Xv, verbose=0)
    pred_reg = preds[0].flatten()
    pred_clf = preds[1].flatten()
    rmse = mean_squared_error(yv_reg, pred_reg, squared=False)
    dir_acc = accuracy_score(yv_dir, (pred_clf >= 0.5).astype(int))

    report = [
        "Stage-1 (1h) training report",
        f"Config: seq_len={seq_len}, batch={batch}, units={units1}/{units2}, epochs={epochs}",
        f"Samples: total={n}, train={len(Xtr)}, val={len(Xv)}",
        f"1h RMSE_pct (reg target units) = {rmse:.6f}",
        f"1h DIR_ACC = {dir_acc:.4f}",
        f"Best model: {ckpt}"
    ]
    (OUT_DIR / "training_report.txt").write_text("\n".join(report))
    print("\n".join(report))


if __name__ == "__main__":
    # small CLI flexibility via env vars
    seq = int(os.environ.get("SEQ_LEN", DEFAULT_SEQ))
    batch = int(os.environ.get("BATCH", DEFAULT_BATCH))
    units1 = int(os.environ.get("UNITS1", DEFAULT_UNITS1))
    units2 = int(os.environ.get("UNITS2", DEFAULT_UNITS2))
    epochs = int(os.environ.get("EPOCHS", DEFAULT_EPOCHS))
    try:
        run(seq_len=seq, batch=batch, units1=units1, units2=units2, epochs=epochs)
    except tf.errors.ResourceExhaustedError:
        print("OOM during Stage-1 train. Try reducing SEQ_LEN/BATCH or run with smaller env vars.")
    except Exception:
        traceback.print_exc()
        raise
