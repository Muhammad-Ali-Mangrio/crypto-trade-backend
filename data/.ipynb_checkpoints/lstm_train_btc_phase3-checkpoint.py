"""
Lightweight Phase-3 trainer for BTCUSDT (multi-horizon).
Designed for CPU and low-memory environments.

- Uses smaller SEQ_LEN and small GRU/LSTM stack.
- Uses tf.data for batching.
- Auto-fallback to lighter configuration on OOM.
- Saves: models/BTCUSDT_phase3/best_model.h5
         models/BTCUSDT_phase3/scaler_and_cols.pkl
         models/BTCUSDT_phase3/training_history.csv
         models/BTCUSDT_phase3/training_report.txt
"""
import os
from pathlib import Path
import traceback
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, accuracy_score

# Paths
DATA_FILE = Path("datasets/processed_phase2/BTCUSDT_phase2.parquet")
OUT_DIR = Path("models/BTCUSDT_phase3")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Default config (safe for low RAM)
SEQ_LEN = 32           # lookback steps (reduce to 16 if OOM)
BATCH_SIZE = 8         # reduce to 4 if OOM
EPOCHS = 40
VAL_SPLIT_RATIO = 0.15
HORIZON_NAMES = ["15m", "1h", "6h", "12h", "24h"]
RANDOM_SEED = 42

np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)


def load_phase2():
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"{DATA_FILE} not found — run create_targets_btc first.")
    df = pd.read_parquet(DATA_FILE)
    return df


def prepare_xy(df, seq_len=SEQ_LEN):
    # drop timestamp-like columns
    ts = [c for c in df.columns if "timestamp" in c.lower() or "open_time" in c.lower() or c.lower() == "date"]
    df_num = df.drop(columns=ts, errors="ignore").copy()

    target_cols = [f"target_{h}" for h in HORIZON_NAMES]
    dir_cols = [f"dir_{h}" for h in HORIZON_NAMES]

    # verify columns exist
    missing = [c for c in target_cols + dir_cols if c not in df_num.columns]
    if missing:
        raise RuntimeError(f"Missing target/dir columns: {missing}")

    feature_cols = [c for c in df_num.columns if c not in (target_cols + dir_cols)]
    X_all = df_num[feature_cols].astype(np.float32).values
    Y_reg_all = df_num[target_cols].astype(np.float32).values
    Y_dir_all = df_num[dir_cols].astype(np.float32).values

    # scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_all).astype(np.float32)

    # produce sequences
    Xs, Yreg, Ydir = [], [], []
    for i in range(len(X_scaled) - seq_len):
        Xs.append(X_scaled[i:i+seq_len])
        Yreg.append(Y_reg_all[i+seq_len])
        Ydir.append(Y_dir_all[i+seq_len])

    Xs = np.array(Xs, dtype=np.float32)
    Yreg = np.array(Yreg, dtype=np.float32)
    Ydir = np.array(Ydir, dtype=np.float32)
    return Xs, Yreg, Ydir, scaler, feature_cols


def build_light_model(n_features, n_horizons, units1=64, units2=32):
    inp = tf.keras.Input(shape=(None, n_features), name="input_seq")
    # small stacked GRU (light on CPU)
    x = tf.keras.layers.GRU(units1, return_sequences=True, activation="tanh")(inp)
    x = tf.keras.layers.Dropout(0.15)(x)
    x = tf.keras.layers.GRU(units2, activation="tanh")(x)
    x = tf.keras.layers.Dropout(0.15)(x)

    dense = tf.keras.layers.Dense(64, activation="relu")(x)
    dense = tf.keras.layers.Dropout(0.2)(dense)

    reg_out = tf.keras.layers.Dense(n_horizons, activation="linear", name="regression")(dense)
    clf_out = tf.keras.layers.Dense(n_horizons, activation="sigmoid", name="classification")(dense)

    model = tf.keras.Model(inputs=inp, outputs=[reg_out, clf_out])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss={"regression": "mse", "classification": "binary_crossentropy"},
        loss_weights={"regression": 1.0, "classification": 0.7},
        metrics={"classification": "accuracy"}
    )
    return model


def make_tf_dataset(X, Yreg, Ydir, batch_size=BATCH_SIZE, shuffle=True):
    ds = tf.data.Dataset.from_tensor_slices((X, {"regression": Yreg, "classification": Ydir}))
    if shuffle:
        ds = ds.shuffle(buffer_size=min(2000, len(X)))
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds


def evaluate_and_report(model, X_val, yv_reg, yv_dir):
    preds = model.predict(X_val, verbose=0)
    pred_reg = preds[0]
    pred_clf = preds[1]

    rmse_list = []
    dir_acc_list = []
    for i, h in enumerate(HORIZON_NAMES):
        rmse = mean_squared_error(yv_reg[:, i], pred_reg[:, i], squared=False)
        rmse_list.append(rmse)
        dir_acc = accuracy_score(yv_dir[:, i], (pred_clf[:, i] >= 0.5).astype(int))
        dir_acc_list.append(dir_acc)

    report_lines = [f"Per-horizon validation metrics:"]
    for i, h in enumerate(HORIZON_NAMES):
        report_lines.append(f"{h} — RMSE: {rmse_list[i]:.6f}, DIR_ACC: {dir_acc_list[i]:.4f}")
    return "\n".join(report_lines), rmse_list, dir_acc_list


def train_main(seq_len=SEQ_LEN, batch_size=BATCH_SIZE, units1=64, units2=32, epochs=EPOCHS):
    df = load_phase2()
    X, Yreg, Ydir, scaler, feat_cols = prepare_xy(df, seq_len=seq_len)

    if len(X) == 0:
        raise RuntimeError("Not enough data to form sequences. Decrease SEQ_LEN.")

    n = len(X)
    split_idx = int((1 - VAL_SPLIT_RATIO) * n)
    Xtr, Xv = X[:split_idx], X[split_idx:]
    ytr_reg, yv_reg = Yreg[:split_idx], Yreg[split_idx:]
    ytr_dir, yv_dir = Ydir[:split_idx], Ydir[split_idx:]

    print(f"Data shapes — Xtr: {Xtr.shape}, Xv: {Xv.shape}")

    train_ds = make_tf_dataset(Xtr, ytr_reg, ytr_dir, batch_size=batch_size, shuffle=True)
    val_ds = make_tf_dataset(Xv, yv_reg, yv_dir, batch_size=batch_size, shuffle=False)

    model = build_light_model(X.shape[2], len(HORIZON_NAMES), units1=units1, units2=units2)
    model.summary()

    ckpt = OUT_DIR / "best_model.h5"
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(str(ckpt), monitor="val_loss", save_best_only=True, verbose=1),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1)
    ]

    print("\n🚀 Starting training (seq_len=%d, batch=%d, units=%d/%d) ..." % (seq_len, batch_size, units1, units2))
    hist = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks, verbose=1)

    # save scaler & feature names
    joblib.dump({"scaler": scaler, "feature_cols": feat_cols, "seq_len": seq_len}, OUT_DIR / "scaler_and_cols.pkl")

    # save history
    hist_df = pd.DataFrame(hist.history)
    hist_df.to_csv(OUT_DIR / "training_history.csv", index=False)

    # evaluate and write report
    report_text, rmse_list, dir_acc_list = evaluate_and_report(model, Xv, yv_reg, yv_dir)
    summary = [
        f"Training finished.",
        f"Best model: {ckpt}",
        f"Config: seq_len={seq_len}, batch={batch_size}, units={units1}/{units2}",
        "",
        report_text
    ]
    (OUT_DIR / "training_report.txt").write_text("\n".join(summary))
    print("\n" + "\n".join(summary))


def try_train_with_fallback():
    # first attempt: conservative config (current defaults)
    try:
        train_main(seq_len=SEQ_LEN, batch_size=BATCH_SIZE, units1=64, units2=32, epochs=EPOCHS)
        return
    except tf.errors.ResourceExhaustedError as e:
        print("OOM detected on first attempt. Auto-fallback to smaller model.\n", str(e))
    except Exception as e:
        # some other error
        print("Training failed:", e)
        traceback.print_exc()
        # do not auto-fallback for non-OOM fatal errors
        return

    # fallback 1: reduce units and batch
    try:
        print("Fallback 1: seq_len -> 32, batch -> 4, units -> 32/16")
        train_main(seq_len=min(SEQ_LEN, 32), batch_size=max(4, BATCH_SIZE//2), units1=32, units2=16, epochs=EPOCHS//2)
        return
    except Exception as e:
        print("Fallback 1 failed:", str(e))
        traceback.print_exc()

    # final fallback: tiny model
    try:
        print("Final fallback: seq_len -> 16, batch -> 4, units -> 16/8, epochs->10")
        train_main(seq_len=max(16, SEQ_LEN//2), batch_size=4, units1=16, units2=8, epochs=10)
        return
    except Exception as e:
        print("Final fallback failed:", str(e))
        traceback.print_exc()
        print("All attempts failed. Consider increasing RAM or using a smaller dataset.")


if __name__ == "__main__":
    try_train_with_fallback()
