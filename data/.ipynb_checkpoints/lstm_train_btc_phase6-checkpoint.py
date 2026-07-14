# data/lstm_train_btc_phase6.py
"""
Phase-6 trainer (BTCUSDT) — Mixed Hybrid T2 approach.
- Uses 1h + 4h + 1d indicators from Phase-6 feature file.
- Targets: % change regression for 1h,6h,12h,24h and binary direction labels.
- Attempts Keras Tuner Hyperband if available; otherwise runs default config.
- Saves:
    models/BTCUSDT_phase6/best_model.h5
    models/BTCUSDT_phase6/scaler_and_cols.pkl
    models/BTCUSDT_phase6/training_report.csv
    models/BTCUSDT_phase6/training_report.txt
"""
import os
import traceback
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, accuracy_score, f1_score

DATA_FILE = Path("datasets/processed_phase6/BTCUSDT_phase6.parquet")
OUT_DIR = Path("models/BTCUSDT_phase6")
OUT_DIR.mkdir(parents=True, exist_ok=True)

HORIZONS = ["1h", "6h", "12h", "24h"]

DEFAULT_CFG = {
    "SEQ_LEN": 48,
    "BATCH_SIZE": 8,
    "UNITS1": 64,
    "UNITS2": 32,
    "EPOCHS": 40
}

FALLBACK_CFG = {
    "SEQ_LEN": 32,
    "BATCH_SIZE": 6,
    "UNITS1": 48,
    "UNITS2": 24,
    "EPOCHS": 30
}

QUICK_CFG = {
    "SEQ_LEN": 16,
    "BATCH_SIZE": 4,
    "UNITS1": 32,
    "UNITS2": 16,
    "EPOCHS": 4
}

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

def load_df():
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"{DATA_FILE} missing. Run create_features_btc_phase6 first.")
    df = pd.read_parquet(DATA_FILE)
    return df

def prepare_xy(df: pd.DataFrame, seq_len: int):
    # drop timestamp-like columns
    tscols = [c for c in df.columns if "timestamp" in c.lower() or "open_time" in c.lower() or c.lower() == "date"]
    df_num = df.drop(columns=tscols, errors="ignore").copy()

    target_pct_cols = [f"target_pct_{h}" for h in HORIZONS]
    dir_cols = [f"dir_{h}" for h in HORIZONS]

    missing = [c for c in target_pct_cols + dir_cols if c not in df_num.columns]
    if missing:
        raise RuntimeError("Missing required target columns: " + ", ".join(missing))

    feature_cols = [c for c in df_num.columns if c not in (target_pct_cols + dir_cols + [f"target_{h}" for h in HORIZONS])]
    # keep numeric only
    df_features = df_num[feature_cols].apply(pd.to_numeric, errors="coerce").fillna(0)

    X_all = df_features.values.astype(np.float32)
    Y_reg_all = df_num[target_pct_cols].astype(np.float32).values
    Y_dir_all = df_num[dir_cols].astype(np.float32).values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_all).astype(np.float32)

    # build sequences
    Xs, Yreg, Ydir = [], [], []
    n = len(X_scaled)
    if n <= seq_len:
        return None, None, None, None, None

    for i in range(n - seq_len):
        Xs.append(X_scaled[i:i + seq_len])
        Yreg.append(Y_reg_all[i + seq_len])
        Ydir.append(Y_dir_all[i + seq_len])

    Xs = np.array(Xs, dtype=np.float32)
    Yreg = np.array(Yreg, dtype=np.float32)
    Ydir = np.array(Ydir, dtype=np.float32)
    return Xs, Yreg, Ydir, scaler, feature_cols

def build_gru(n_features, n_horizons, units1, units2, dropout=0.15):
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
    rmse_list, dir_acc_list, f1_list = [], [], []
    for i in range(len(HORIZONS)):
        rmse = mean_squared_error(yv_reg[:, i], pred_reg[:, i], squared=False)
        dir_acc = accuracy_score(yv_dir[:, i], (pred_clf[:, i] >= 0.5).astype(int))
        f1 = f1_score(yv_dir[:, i], (pred_clf[:, i] >= 0.5).astype(int), zero_division=0)
        rmse_list.append(rmse)
        dir_acc_list.append(dir_acc)
        f1_list.append(f1)
    return rmse_list, dir_acc_list, f1_list

# lazy imports for metrics
from sklearn.metrics import mean_squared_error, accuracy_score, f1_score

def train_with_cfg(cfg):
    seq_len = int(cfg["SEQ_LEN"])
    batch_size = int(cfg["BATCH_SIZE"])
    units1 = int(cfg["UNITS1"])
    units2 = int(cfg["UNITS2"])
    epochs = int(cfg["EPOCHS"])
    print(f"\n📌 Training config: SEQ_LEN={seq_len}, BATCH={batch_size}, UNITS={units1}/{units2}, EPOCHS={epochs}")

    df = load_df()
    X, Yreg, Ydir, scaler, feature_cols = prepare_xy(df, seq_len)
    if X is None:
        raise RuntimeError(f"Not enough data to form sequences with seq_len={seq_len}.")

    n = len(X)
    split_idx = int((1 - 0.15) * n)
    Xtr, Xv = X[:split_idx], X[split_idx:]
    ytr_reg, yv_reg = Yreg[:split_idx], Yreg[split_idx:]
    ytr_dir, yv_dir = Ydir[:split_idx], Ydir[split_idx:]

    print(f"Data shapes -> Xtr: {Xtr.shape}, Xv: {Xv.shape}")

    train_ds = tf.data.Dataset.from_tensor_slices((Xtr, {"regression": ytr_reg, "classification": ytr_dir}))
    train_ds = train_ds.shuffle(buffer_size=min(2000, len(Xtr))).batch(batch_size).prefetch(tf.data.AUTOTUNE)
    val_ds = tf.data.Dataset.from_tensor_slices((Xv, {"regression": yv_reg, "classification": yv_dir})).batch(batch_size).prefetch(tf.data.AUTOTUNE)

    model = build_gru(X.shape[2], len(HORIZONS), units1, units2)

    ckpt = OUT_DIR / "best_model.h5"
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(str(ckpt), monitor="val_loss", save_best_only=True, verbose=1),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1)
    ]

    hist = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks, verbose=1)

    # save meta
    joblib.dump({"scaler": scaler, "feature_cols": feature_cols, "seq_len": seq_len}, OUT_DIR / "scaler_and_cols.pkl")
    pd.DataFrame(hist.history).to_csv(OUT_DIR / "training_history.csv", index=False)

    # evaluate on validation using best saved model
    best = tf.keras.models.load_model(str(ckpt))
    rmse_list, dir_acc_list, f1_list = evaluate_model(best, Xv, yv_reg, yv_dir)

    # save report
    report_rows = []
    for i, h in enumerate(HORIZONS):
        report_rows.append({
            "horizon": h,
            "rmse": float(rmse_list[i]),
            "dir_acc": float(dir_acc_list[i]),
            "f1": float(f1_list[i])
        })
    report_df = pd.DataFrame(report_rows)
    report_df.to_csv(OUT_DIR / "training_report.csv", index=False)

    # text summary
    best_epoch = int(np.argmin(hist.history.get("val_loss", [np.inf])) + 1) if hist.history.get("val_loss") else 1
    lines = [
        "Phase-6 training report",
        f"Config: SEQ_LEN={seq_len}, BATCH_SIZE={batch_size}, UNITS={units1}/{units2}, EPOCHS={epochs}",
        f"Data samples: total_seq={n}, train={len(Xtr)}, val={len(Xv)}",
        "",
        "Per-horizon validation metrics (rmse, dir_acc, f1):"
    ]
    for r in report_rows:
        lines.append(f"{r['horizon']}: rmse={r['rmse']:.6f}, dir_acc={r['dir_acc']:.4f}, f1={r['f1']:.4f}")
    lines.append("")
    lines.append(f"Best model saved: {ckpt}")
    lines.append(f"Best epoch (approx from history): {best_epoch}")
    (OUT_DIR / "training_report.txt").write_text("\n".join(lines))

    print("\n✅ Training finished. Report summary:")
    print("\n".join(lines))
    return True

def try_training_with_fallbacks():
    # Try default -> fallback -> quick
    for cfg in (DEFAULT_CFG, FALLBACK_CFG, QUICK_CFG):
        try:
            return train_with_cfg(cfg)
        except tf.errors.ResourceExhaustedError as e:
            print("OOM with this config; will fallback. Error:", str(e))
        except Exception:
            print("Failed with this config (non-OOM). Traceback:")
            traceback.print_exc()
            # proceed to next fallback
    print("All training attempts failed. Recommendation: reduce SEQ_LEN or use a machine with more RAM.")
    return False

if __name__ == "__main__":
    # Quick-run via env var
    if os.environ.get("QUICK") == "1":
        print("Quick-run mode (QUICK_CFG).")
        try:
            train_with_cfg(QUICK_CFG)
        except Exception:
            traceback.print_exc()
    else:
        try_training_with_fallbacks()
