# data/lstm_train_btc_phase6B.py
"""
Phase-6B Trainer (memory-adaptive) — BTCUSDT
Auto-fallbacks to smaller configs on OOM so training can run on low-RAM CPU.
Saves:
 - models/BTCUSDT_phase6B/best_model.h5
 - models/BTCUSDT_phase6B/scaler_and_cols.pkl
 - models/BTCUSDT_phase6B/training_history.csv
 - models/BTCUSDT_phase6B/training_report.txt
Run:
 python -m data.lstm_train_btc_phase6B
"""
import os, traceback
from pathlib import Path
import numpy as np, pandas as pd, joblib, tensorflow as tf
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, accuracy_score

# Prevent TF from trying to allocate all threads/memory unnecessarily
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)

DATA_FILE = Path("datasets/processed_phase6B/BTCUSDT_phase6B.parquet")
OUT_DIR = Path("models/BTCUSDT_phase6B")
OUT_DIR.mkdir(parents=True, exist_ok=True)

HORIZONS = ["1h", "6h", "12h", "24h"]

SEED = 42
np.random.seed(SEED); tf.random.set_seed(SEED)

# Baseline (small, CPU-friendly)
CONFIGS = [
    {"name": "baseline", "SEQ_LEN": 48, "BATCH": 4, "UNITS1": 32, "UNITS2": 16, "EPOCHS": 30},
    {"name": "fallback_a", "SEQ_LEN": 32, "BATCH": 4, "UNITS1": 24, "UNITS2": 12, "EPOCHS": 25},
    {"name": "fallback_b", "SEQ_LEN": 24, "BATCH": 2, "UNITS1": 16, "UNITS2": 8, "EPOCHS": 20},
    {"name": "fallback_c", "SEQ_LEN": 16, "BATCH": 2, "UNITS1": 12, "UNITS2": 6, "EPOCHS": 12},
]

def load_df():
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"{DATA_FILE} not found. Run create_features script first.")
    return pd.read_parquet(DATA_FILE)

def prepare_xy(df, seq_len):
    # drop timestamp-like columns
    tscols = [c for c in df.columns if "timestamp" in c.lower() or "open_time" in c.lower() or c.lower()=="date"]
    target_cols = [f"target_pct_{h}" for h in HORIZONS]
    dir_cols = [f"dir_{h}" for h in HORIZONS]

    missing = [c for c in target_cols + dir_cols if c not in df.columns]
    if missing:
        raise RuntimeError("Missing required target columns: " + ", ".join(missing))

    df_num = df.drop(columns=tscols, errors="ignore").copy()

    feature_cols = [c for c in df_num.columns if c not in (target_cols + dir_cols)]
    X_all = df_num[feature_cols].astype("float32").values
    Y_reg_all = df_num[target_cols].astype("float32").values
    Y_dir_all = df_num[dir_cols].astype("float32").values

    if len(X_all) <= seq_len:
        return None, None, None, None, None

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_all).astype("float32")

    Xs, Yreg, Ydir = [], [], []
    n = len(X_scaled)
    for i in range(n - seq_len):
        Xs.append(X_scaled[i:i+seq_len])
        Yreg.append(Y_reg_all[i+seq_len])
        Ydir.append(Y_dir_all[i+seq_len])

    Xs = np.array(Xs, dtype="float32")
    Yreg = np.array(Yreg, dtype="float32")
    Ydir = np.array(Ydir, dtype="float32")
    return Xs, Yreg, Ydir, scaler, feature_cols

def build_model(n_features, units1, units2, dropout=0.18):
    inp = tf.keras.Input(shape=(None, n_features), name="inp")
    x = tf.keras.layers.GRU(units1, return_sequences=True, activation="tanh")(inp)
    x = tf.keras.layers.Dropout(dropout)(x)
    x = tf.keras.layers.GRU(units2, activation="tanh")(x)
    x = tf.keras.layers.Dense(max(32, units2*2), activation="relu")(x)
    x = tf.keras.layers.Dropout(dropout)(x)
    reg = tf.keras.layers.Dense(len(HORIZONS), activation="linear", name="regression")(x)
    cls = tf.keras.layers.Dense(len(HORIZONS), activation="sigmoid", name="classification")(x)
    model = tf.keras.Model(inputs=inp, outputs=[reg, cls])
    opt = tf.keras.optimizers.Adam(learning_rate=5e-5, clipnorm=1.0)
    model.compile(optimizer=opt,
                  loss={"regression":"mse", "classification":"binary_crossentropy"},
                  loss_weights={"regression":0.8, "classification":1.2},
                  metrics={"classification":"accuracy"})
    return model

def evaluate_model(model, X_val, yv_reg, yv_dir):
    pr = model.predict(X_val, verbose=0)
    pr_reg, pr_cls = pr[0], pr[1]
    rmse_list, dir_acc_list = [], []
    for i in range(len(HORIZONS)):
        rmse = mean_squared_error(yv_reg[:, i], pr_reg[:, i], squared=False)
        dir_acc = accuracy_score(yv_dir[:, i], (pr_cls[:, i] >= 0.5).astype(int))
        rmse_list.append(rmse)
        dir_acc_list.append(dir_acc)
    return rmse_list, dir_acc_list

def train_with_config(cfg):
    print(f"\n--- Attempting config: {cfg['name']} (SEQ_LEN={cfg['SEQ_LEN']}, BATCH={cfg['BATCH']}, UNITS={cfg['UNITS1']}/{cfg['UNITS2']}) ---")
    df = load_df()
    X, Yreg, Ydir, scaler, feature_cols = prepare_xy(df, int(cfg["SEQ_LEN"]))
    if X is None:
        raise RuntimeError(f"Not enough data for SEQ_LEN={cfg['SEQ_LEN']}. Reduce SEQ_LEN or increase dataset.")

    # time-series split
    n = len(X)
    split_idx = int(0.85 * n)
    Xtr, Xv = X[:split_idx], X[split_idx:]
    ytr_reg, yv_reg = Yreg[:split_idx], Yreg[split_idx:]
    ytr_dir, yv_dir = Ydir[:split_idx], Ydir[split_idx:]

    # tf.data pipeline (memory friendly)
    train_ds = tf.data.Dataset.from_tensor_slices((Xtr, {"regression": ytr_reg, "classification": ytr_dir}))
    train_ds = train_ds.shuffle(buffer_size=min(2000, len(Xtr))).batch(int(cfg["BATCH"])).prefetch(tf.data.AUTOTUNE)
    val_ds = tf.data.Dataset.from_tensor_slices((Xv, {"regression": yv_reg, "classification": yv_dir})).batch(int(cfg["BATCH"])).prefetch(tf.data.AUTOTUNE)

    model = build_model(X.shape[2], int(cfg["UNITS1"]), int(cfg["UNITS2"]))

    ck = OUT_DIR / "best_model.h5"
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(str(ck), monitor="val_loss", save_best_only=True, verbose=1),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6, verbose=1)
    ]

    hist = model.fit(train_ds, validation_data=val_ds, epochs=int(cfg["EPOCHS"]), callbacks=callbacks, verbose=1)

    # save scaler, features, seq_len
    joblib.dump({"scaler": scaler, "feature_cols": feature_cols, "seq_len": int(cfg["SEQ_LEN"])},
                OUT_DIR / "scaler_and_cols.pkl")

    pd.DataFrame(hist.history).to_csv(OUT_DIR / "training_history.csv", index=False)

    # evaluate best saved model
    best = tf.keras.models.load_model(str(ck))
    rmse_list, dir_acc_list = evaluate_model(best, Xv, yv_reg, yv_dir)

    # write report
    lines = [
        "Phase-6B training report",
        f"Config: {cfg}",
        f"Data samples: total_seq={n}, train={len(Xtr)}, val={len(Xv)}",
        "",
        "Per-horizon validation metrics (RMSE_abs, DIR_ACC):"
    ]
    for i, h in enumerate(HORIZONS):
        lines.append(f"{h}: RMSE={rmse_list[i]:.6f}, DIR_ACC={dir_acc_list[i]:.4f}")
    lines.append(f"\nBest model saved: {OUT_DIR / 'best_model.h5'}")
    (OUT_DIR / "training_report.txt").write_text("\n".join(lines))
    print("\n✅ Training finished. Report:\n" + "\n".join(lines))
    return True

def main():
    last_err = None
    for cfg in CONFIGS:
        try:
            train_with_config(cfg)
            return
        except tf.errors.ResourceExhaustedError as oom:
            print("\n⚠️ OOM encountered with this config. Will try a smaller config.\n")
            last_err = oom
            # clear session and collect garbage
            tf.keras.backend.clear_session()
            import gc; gc.collect()
            continue
        except Exception as e:
            print("\n❌ Training failed with exception (not OOM).")
            traceback.print_exc()
            last_err = e
            break

    print("\nAll configs failed." )
    if last_err is not None:
        print("Last error:", str(last_err))

if __name__ == "__main__":
    main()
