# data/lstm_train_bnb_phase8_hybrid.py
"""
Phase-8 Hybrid trainer — BNBUSDT
- Uses Conv1D (local pattern extraction) + GRU (sequence memory)
- Trains for multi-horizon regression (% change) + classification (dir)
- Saves:
    models/BNBUSDT/BNBUSDT_phase8/best_model.h5
    models/BNBUSDT/BNBUSDT_phase8/scaler_and_cols.pkl
    models/BNBUSDT/BNBUSDT_phase8/training_history.csv
    models/BNBUSDT/BNBUSDT_phase8/training_report.txt
"""
import os, traceback
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, accuracy_score

# Config
DATA_FILE = Path("datasets/processed/BNBUSDT/processed_phase8/BNBUSDT_phase8.parquet")
OUT_DIR = Path("models/BNBUSDT/BNBUSDT_phase8")
OUT_DIR.mkdir(parents=True, exist_ok=True)

HORIZONS = ["1h", "6h", "12h", "24h"]
SEQ_LEN = int(os.environ.get("SEQ_LEN", 32))     # small by default (32 x 15m = 8h)
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", 8))
UNITS1 = int(os.environ.get("UNITS1", 64))
UNITS2 = int(os.environ.get("UNITS2", 32))
EPOCHS = int(os.environ.get("EPOCHS", 40))
VAL_SPLIT = 0.15
SEED = 42

np.random.seed(SEED)
tf.random.set_seed(SEED)

def load_df():
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"{DATA_FILE} not found. Run create_features_bnb_phase8.py first.")
    df = pd.read_parquet(DATA_FILE)
    return df

def prepare_xy(df, seq_len=SEQ_LEN):
    tscols = [c for c in df.columns if "timestamp" in c.lower() or "open_time" in c.lower() or c.lower()=="date"]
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

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_all).astype(np.float32)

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

def build_model(n_features, n_horizons, units1=UNITS1, units2=UNITS2, dropout=0.18, lr=1e-4):
    inp = tf.keras.Input(shape=(None, n_features), name="input_seq")
    # local conv blocks
    x = tf.keras.layers.Conv1D(64, kernel_size=3, padding="same", activation="relu")(inp)
    x = tf.keras.layers.Conv1D(64, kernel_size=5, padding="same", activation="relu")(x)
    x = tf.keras.layers.Dropout(dropout)(x)
    # memory
    x = tf.keras.layers.Bidirectional(tf.keras.layers.GRU(units1, return_sequences=True))(x)
    x = tf.keras.layers.Dropout(dropout)(x)
    x = tf.keras.layers.GRU(units2)(x)
    x = tf.keras.layers.LayerNormalization()(x)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.18)(x)

    reg_out = tf.keras.layers.Dense(n_horizons, activation="linear", name="regression")(x)
    clf_out = tf.keras.layers.Dense(n_horizons, activation="sigmoid", name="classification")(x)

    model = tf.keras.Model(inputs=inp, outputs=[reg_out, clf_out])
    opt = tf.keras.optimizers.Adam(learning_rate=lr, clipnorm=1.0)
    model.compile(
        optimizer=opt,
        loss={"regression": "mse", "classification": "binary_crossentropy"},
        loss_weights={"regression": 1.0, "classification": 0.9},
        metrics={"classification": "accuracy"}
    )
    return model

def evaluate_model(model, X_val, yv_reg, yv_dir):
    preds = model.predict(X_val, verbose=0)
    pred_reg = preds[0]
    pred_clf = preds[1]
    rmse_list, dir_acc_list = [], []
    for i in range(len(HORIZONS)):
        rmse = mean_squared_error(yv_reg[:, i], pred_reg[:, i], squared=False)
        dir_acc = accuracy_score(yv_dir[:, i], (pred_clf[:, i] >= 0.5).astype(int))
        rmse_list.append(rmse)
        dir_acc_list.append(dir_acc)
    return rmse_list, dir_acc_list

def run():
    print("📌 Phase-8 Hybrid trainer for BNB — config:")
    print(f" SEQ_LEN={SEQ_LEN}, BATCH={BATCH_SIZE}, UNITS={UNITS1}/{UNITS2}, EPOCHS={EPOCHS}")
    df = load_df()
    X, Yreg, Ydir, scaler, feature_cols = prepare_xy(df, seq_len=SEQ_LEN)
    if X is None:
        raise RuntimeError("Not enough rows for seq_len. Reduce SEQ_LEN or provide more data.")

    n = len(X)
    split_idx = int((1 - VAL_SPLIT) * n)
    Xtr, Xv = X[:split_idx], X[split_idx:]
    ytr_reg, yv_reg = Yreg[:split_idx], Yreg[split_idx:]
    ytr_dir, yv_dir = Ydir[:split_idx], Ydir[split_idx:]

    print("Data shapes ->", Xtr.shape, Xv.shape)

    train_ds = tf.data.Dataset.from_tensor_slices((Xtr, {"regression": ytr_reg, "classification": ytr_dir}))
    train_ds = train_ds.shuffle(buffer_size=min(2000, len(Xtr))).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    val_ds = tf.data.Dataset.from_tensor_slices((Xv, {"regression": yv_reg, "classification": yv_dir})).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

    model = build_model(X.shape[2], len(HORIZONS))
    ckpt = OUT_DIR / "best_model.h5"
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(str(ckpt), monitor="val_loss", save_best_only=True, verbose=1),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1)
    ]

    hist = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=callbacks, verbose=1)

    # save scaler & meta
    joblib.dump({"scaler": scaler, "feature_cols": feature_cols, "seq_len": SEQ_LEN}, OUT_DIR / "scaler_and_cols.pkl")
    pd.DataFrame(hist.history).to_csv(OUT_DIR / "training_history.csv", index=False)

    # Evaluate saved best
    best = tf.keras.models.load_model(str(ckpt))
    rmse_list, dir_acc_list = evaluate_model(best, Xv, yv_reg, yv_dir)

    # Training report
    lines = []
    lines.append("Phase-8 training report (BNB hybrid)")
    lines.append(f"Config: SEQ_LEN={SEQ_LEN}, BATCH={BATCH_SIZE}, UNITS={UNITS1}/{UNITS2}, EPOCHS={EPOCHS}")
    lines.append(f"Data samples: total_seq={n}, train={len(Xtr)}, val={len(Xv)}")
    lines.append("")
    lines.append("Per-horizon validation metrics:")
    for i, h in enumerate(HORIZONS):
        lines.append(f"{h}: RMSE = {rmse_list[i]:.6f}, DIR_ACC = {dir_acc_list[i]:.4f}")
    lines.append("")
    lines.append(f"Best model saved: {ckpt}")
    (OUT_DIR / "training_report.txt").write_text("\n".join(lines))
    print("\n✅ Training finished. Report:\n")
    print("\n".join(lines))

if __name__ == "__main__":
    try:
        run()
    except tf.errors.ResourceExhaustedError:
        print("OOM — try reducing SEQ_LEN or BATCH_SIZE or running fallback config.")
        traceback.print_exc()
    except Exception:
        traceback.print_exc()
        raise
