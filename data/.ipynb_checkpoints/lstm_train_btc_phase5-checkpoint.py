# data/lstm_train_btc_phase5.py
"""
Phase-5 trainer (CPU-friendly) — BTCUSDT
- Uses percent-change regression targets (target_pct_*)
- Multi-task: regression (predict % change) + binary classification (dir_*)
- Avoids Conv1D (which caused OOM on CPU); uses lightweight GRU stack
- Auto-fallback to smaller configs on OOM
- Saves:
    models/BTCUSDT_phase5/best_model.h5
    models/BTCUSDT_phase5/scaler_and_cols.pkl
    models/BTCUSDT_phase5/training_history.csv
    models/BTCUSDT_phase5/training_report.txt
"""
import traceback
import os
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, accuracy_score

# ---- Config (tweak if needed) ----
DATA_FILE = Path("datasets/processed_phase4/BTCUSDT_phase4.parquet")
OUT_DIR = Path("models/BTCUSDT_phase5")
OUT_DIR.mkdir(parents=True, exist_ok=True)

HORIZONS = ["15m", "1h", "6h", "12h", "24h"]

# Default (balanced) config — these will be used on first attempt
DEFAULT = {
    "SEQ_LEN": 48,     # 48 * 15m = 12 hours lookback; reduce if OOM
    "BATCH_SIZE": 8,   # reduce to 4 if OOM
    "UNITS1": 64,
    "UNITS2": 32,
    "EPOCHS": 40,
}

# Quick test config (very small — for end-to-end smoke test)
QUICK = {
    "SEQ_LEN": 16,
    "BATCH_SIZE": 4,
    "UNITS1": 32,
    "UNITS2": 16,
    "EPOCHS": 2,
}

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)


# ---- Utilities ----
def load_df(path=DATA_FILE):
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run create_features_btc_phase4.py first.")
    df = pd.read_parquet(path)
    return df


def prepare_xy(df, seq_len):
    # remove timestamp-like columns
    tscols = [c for c in df.columns if "timestamp" in c.lower() or "open_time" in c.lower() or c.lower() == "date"]
    df_num = df.drop(columns=tscols, errors="ignore").copy()

    target_pct_cols = [f"target_pct_{h}" for h in HORIZONS]
    dir_cols = [f"dir_{h}" for h in HORIZONS]

    missing = [c for c in target_pct_cols + dir_cols if c not in df_num.columns]
    if missing:
        raise RuntimeError("Missing required target columns: " + ", ".join(missing))

    feature_cols = [c for c in df_num.columns if c not in (target_pct_cols + dir_cols)]

    X_all = df_num[feature_cols].astype(np.float32).values
    Y_reg_all = df_num[target_pct_cols].astype(np.float32).values
    Y_dir_all = df_num[dir_cols].astype(np.float32).values

    # scaling
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_all).astype(np.float32)

    # sequences
    Xs, Yreg, Ydir = [], [], []
    n = len(X_scaled)
    if n <= seq_len:
        return None, None, None, None, None  # not enough rows

    for i in range(n - seq_len):
        Xs.append(X_scaled[i:i + seq_len])
        Yreg.append(Y_reg_all[i + seq_len])
        Ydir.append(Y_dir_all[i + seq_len])

    Xs = np.array(Xs, dtype=np.float32)
    Yreg = np.array(Yreg, dtype=np.float32)
    Ydir = np.array(Ydir, dtype=np.float32)
    return Xs, Yreg, Ydir, scaler, feature_cols


def build_gru_model(n_features, n_horizons, units1, units2, dropout=0.15):
    inp = tf.keras.Input(shape=(None, n_features), name="input_seq")
    x = tf.keras.layers.GRU(units1, return_sequences=True, activation="tanh")(inp)
    x = tf.keras.layers.Dropout(dropout)(x)
    x = tf.keras.layers.GRU(units2, activation="tanh")(x)
    x = tf.keras.layers.Dropout(dropout)(x)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.18)(x)

    reg_out = tf.keras.layers.Dense(n_horizons, activation="linear", name="regression")(x)
    clf_out = tf.keras.layers.Dense(n_horizons, activation="sigmoid", name="classification")(x)

    model = tf.keras.Model(inputs=inp, outputs=[reg_out, clf_out])
    opt = tf.keras.optimizers.Adam(learning_rate=1e-4, clipnorm=1.0)
    model.compile(optimizer=opt,
                  loss={"regression": "mse", "classification": "binary_crossentropy"},
                  loss_weights={"regression": 1.0, "classification": 0.8},
                  metrics={"classification": "accuracy"})
    return model


def evaluate_model(model, X_val, yv_reg, yv_dir):
    preds = model.predict(X_val, verbose=0)
    pred_reg = preds[0]
    pred_clf = preds[1]
    rmse_list = []
    dir_acc_list = []
    for i in range(len(HORIZONS)):
        rmse = mean_squared_error(yv_reg[:, i], pred_reg[:, i], squared=False)
        dir_acc = accuracy_score(yv_dir[:, i], (pred_clf[:, i] >= 0.5).astype(int))
        rmse_list.append(rmse)
        dir_acc_list.append(dir_acc)
    return rmse_list, dir_acc_list


# sklearn metrics imported lazily to avoid unused import warning earlier
from sklearn.metrics import mean_squared_error, accuracy_score


# ---- Training runner with fallback ----
def run_training(cfg):
    seq_len = int(cfg["SEQ_LEN"])
    batch_size = int(cfg["BATCH_SIZE"])
    units1 = int(cfg["UNITS1"])
    units2 = int(cfg["UNITS2"])
    epochs = int(cfg["EPOCHS"])

    print(f"\n📌 Training config: SEQ_LEN={seq_len}, BATCH={batch_size}, UNITS={units1}/{units2}, EPOCHS={epochs}")
    df = load_df()
    X, Yreg, Ydir, scaler, feature_cols = prepare_xy(df, seq_len)
    if X is None:
        raise RuntimeError(f"Not enough data to form sequences with seq_len={seq_len}. Reduce SEQ_LEN or increase data.")

    n = len(X)
    split_idx = int((1 - 0.15) * n)
    Xtr, Xv = X[:split_idx], X[split_idx:]
    ytr_reg, yv_reg = Yreg[:split_idx], Yreg[split_idx:]
    ytr_dir, yv_dir = Ydir[:split_idx], Ydir[split_idx:]

    print(f"Data shapes -> Xtr: {Xtr.shape}, Xv: {Xv.shape}")

    # tf.data pipeline
    train_ds = tf.data.Dataset.from_tensor_slices((Xtr, {"regression": ytr_reg, "classification": ytr_dir}))
    train_ds = train_ds.shuffle(buffer_size=min(2000, len(Xtr))).batch(batch_size).prefetch(tf.data.AUTOTUNE)
    val_ds = tf.data.Dataset.from_tensor_slices((Xv, {"regression": yv_reg, "classification": yv_dir})).batch(batch_size).prefetch(tf.data.AUTOTUNE)

    model = build_gru_model(X.shape[2], len(HORIZONS), units1, units2)

    ckpt = OUT_DIR / "best_model.h5"
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(str(ckpt), monitor="val_loss", save_best_only=True, verbose=1),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1)
    ]

    hist = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks, verbose=1)

    # save scaler & meta
    joblib.dump({"scaler": scaler, "feature_cols": feature_cols, "seq_len": seq_len}, OUT_DIR / "scaler_and_cols.pkl")

    # save history
    pd.DataFrame(hist.history).to_csv(OUT_DIR / "training_history.csv", index=False)

    # evaluate using best saved model (load to be safe)
    best = tf.keras.models.load_model(str(ckpt))
    rmse_list, dir_acc_list = evaluate_model(best, Xv, yv_reg, yv_dir)

    # training report
    lines = []
    lines.append("Phase-5 training report")
    lines.append(f"Config: SEQ_LEN={seq_len}, BATCH_SIZE={batch_size}, UNITS={units1}/{units2}, EPOCHS={epochs}")
    lines.append(f"Data samples: total_seq={n}, train={len(Xtr)}, val={len(Xv)}")
    lines.append("")
    lines.append("Per-horizon validation metrics:")
    for i, h in enumerate(HORIZONS):
        lines.append(f"{h}: RMSE_pct = {rmse_list[i]:.6f}, DIR_ACC = {dir_acc_list[i]:.4f}")
    lines.append("")
    lines.append(f"Best model saved: {ckpt}")

    (OUT_DIR / "training_report.txt").write_text("\n".join(lines))
    print("\n✅ Training finished. Report:")
    print("\n".join(lines))


def try_with_fallbacks():
    # Attempt 1: DEFAULT
    try:
        run_training(DEFAULT)
        return
    except tf.errors.ResourceExhaustedError as e:
        print("OOM on DEFAULT config — will fallback. Error:\n", str(e))
    except Exception as e:
        print("Failed on DEFAULT with error:")
        traceback.print_exc()
        # If it's not OOM, stop here so user can inspect
        return

    # Fallback 1: reduce units & batch
    cfg1 = DEFAULT.copy()
    cfg1.update({"SEQ_LEN": min(DEFAULT["SEQ_LEN"], 32), "BATCH_SIZE": max(4, DEFAULT["BATCH_SIZE"] // 2), "UNITS1": 32, "UNITS2": 16, "EPOCHS": max(8, DEFAULT["EPOCHS"] // 2)})
    try:
        print("\n--- Trying fallback 1 ---")
        run_training(cfg1)
        return
    except tf.errors.ResourceExhaustedError as e:
        print("OOM on fallback1 — will try fallback2. Error:\n", str(e))
    except Exception:
        print("Failed fallback1 (non-OOM).")
        traceback.print_exc()
        return

    # Fallback 2: tiny model / quick run
    cfg2 = DEFAULT.copy()
    cfg2.update({"SEQ_LEN": 16, "BATCH_SIZE": 4, "UNITS1": 16, "UNITS2": 8, "EPOCHS": 6})
    try:
        print("\n--- Trying fallback 2 (tiny model) ---")
        run_training(cfg2)
        return
    except Exception:
        print("Final fallback failed.")
        traceback.print_exc()
        print("All attempts failed. Recommend: reduce dataset, reduce SEQ_LEN or use a machine with more RAM.")


if __name__ == "__main__":
    # Quick-run convenience: set env QUICK=1 to run quick smoke test
    if os.environ.get("QUICK") == "1":
        print("Running QUICK smoke test (very small)...")
        try:
            run_training(QUICK)
        except Exception as e:
            print("Quick-run failed:")
            traceback.print_exc()
    else:
        try_with_fallbacks()
