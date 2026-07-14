# data/BinanceCoin/lstm_train_bnb_phase10_multi.py
"""
Phase-10 multi-horizon trainer for BNB (6h,12h,24h).
Saves:
  models/BNBUSDT/BNBUSDT_phase10_multi/best_model.h5
  models/BNBUSDT/BNBUSDT_phase10_multi/scaler_and_cols.pkl
  models/BNBUSDT/BNBUSDT_phase10_multi/training_history.csv
  models/BNBUSDT/BNBUSDT_phase10_multi/training_report.txt
"""
import os, traceback
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, accuracy_score

DATA_FILE = Path("datasets/processed/BNBUSDT/processed_phase10/BNBUSDT_phase10.parquet")
OUT_DIR = Path("models/BNBUSDT/BNBUSDT_phase10_multi")
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEQ_LEN = int(os.environ.get("SEQ_LEN", 64))
BATCH = int(os.environ.get("BATCH", 8))
UNITS1 = int(os.environ.get("UNITS1", 64))
UNITS2 = int(os.environ.get("UNITS2", 32))
EPOCHS = int(os.environ.get("EPOCHS", 50))

HORIZONS = ["6h", "12h", "24h"]
HORIZON_STEPS = {"6h":24, "12h":48, "24h":96}  # for reference

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

def load_df():
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"{DATA_FILE} missing. Run create_features_bnb_phase10.py first.")
    return pd.read_parquet(DATA_FILE)

def prepare_xy(df, seq_len=SEQ_LEN):
    tscols = [c for c in df.columns if "timestamp" in c.lower() or "open_time" in c.lower() or c.lower()=="date"]
    df_num = df.drop(columns=tscols, errors="ignore").copy()

    target_pct_cols = [f"target_pct_{h}" for h in HORIZONS]
    dir_cols = [f"dir_{h}" for h in HORIZONS]
    missing = [c for c in target_pct_cols + dir_cols if c not in df_num.columns]
    if missing:
        raise RuntimeError("Missing target columns: " + ", ".join(missing))

    feature_cols = [c for c in df_num.columns if c not in (target_pct_cols + dir_cols)]
    X_all = df_num[feature_cols].astype(np.float32).values
    Y_reg_all = df_num[target_pct_cols].astype(np.float32).values
    Y_dir_all = df_num[dir_cols].astype(np.int32).values

    if len(X_all) <= seq_len:
        return None, None, None, None, None

    scaler = StandardScaler()
    Xs_all = scaler.fit_transform(X_all).astype(np.float32)

    Xs, Yreg, Ydir = [], [], []
    for i in range(len(Xs_all) - seq_len):
        Xs.append(Xs_all[i:i+seq_len])
        Yreg.append(Y_reg_all[i+seq_len])
        Ydir.append(Y_dir_all[i+seq_len])

    Xs = np.array(Xs, dtype=np.float32)
    Yreg = np.array(Yreg, dtype=np.float32)
    Ydir = np.array(Ydir, dtype=np.int32)
    return Xs, Yreg, Ydir, scaler, feature_cols

def build_model(n_features, n_horizons=len(HORIZONS)):
    inp = tf.keras.Input(shape=(None, n_features))
    x = tf.keras.layers.GRU(UNITS1, return_sequences=True, activation="tanh")(inp)
    x = tf.keras.layers.Dropout(0.2)(x)
    x = tf.keras.layers.GRU(UNITS2, activation="tanh")(x)
    x = tf.keras.layers.LayerNormalization()(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.18)(x)

    reg = tf.keras.layers.Dense(n_horizons, activation="linear", name="regression")(x)
    clf = tf.keras.layers.Dense(n_horizons, activation="sigmoid", name="classification")(x)

    model = tf.keras.Model(inp, [reg, clf])
    opt = tf.keras.optimizers.Adam(learning_rate=1e-4, clipnorm=1.0)
    # loss_weights help place more emphasis on directional accuracy vs raw regression error
    model.compile(optimizer=opt,
                  loss={"regression":"mse", "classification":"binary_crossentropy"},
                  loss_weights={"regression":0.6, "classification":1.0},
                  metrics={"classification":"accuracy"})
    return model

def run():
    df = load_df()
    X, Yreg, Ydir, scaler, feature_cols = prepare_xy(df)
    if X is None:
        raise RuntimeError("Not enough rows to form sequences.")
    n = len(X)
    split = int(0.85 * n)
    Xtr, Xv = X[:split], X[split:]
    ytr_reg, yv_reg = Yreg[:split], Yreg[split:]
    ytr_dir, yv_dir = Ydir[:split], Ydir[split:]

    print("Data shapes ->", Xtr.shape, Xv.shape)
    train_ds = tf.data.Dataset.from_tensor_slices((Xtr, {"regression": ytr_reg, "classification": ytr_dir})).shuffle(2000).batch(BATCH).prefetch(tf.data.AUTOTUNE)
    val_ds = tf.data.Dataset.from_tensor_slices((Xv, {"regression": yv_reg, "classification": yv_dir})).batch(BATCH).prefetch(tf.data.AUTOTUNE)

    model = build_model(X.shape[2], len(HORIZONS))
    ckpt = OUT_DIR / "best_model.h5"
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(str(ckpt), monitor="val_loss", save_best_only=True, verbose=1),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6, verbose=1),
    ]

    hist = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=callbacks, verbose=1)

    pd.DataFrame(hist.history).to_csv(OUT_DIR / "training_history.csv", index=False)
    joblib.dump({"scaler": scaler, "feature_cols": feature_cols, "seq_len": SEQ_LEN}, OUT_DIR / "scaler_and_cols.pkl")

    best = tf.keras.models.load_model(str(ckpt))
    preds = best.predict(Xv, verbose=0)
    pred_reg, pred_clf = preds[0], preds[1]
    rmse_list, acc_list = [], []
    for i, h in enumerate(HORIZONS):
        rmse = mean_squared_error(yv_reg[:, i], pred_reg[:, i], squared=False)
        acc = accuracy_score(yv_dir[:, i], (pred_clf[:, i] >= 0.5).astype(int))
        rmse_list.append(rmse)
        acc_list.append(acc)

    lines = [
        "Phase-10 multi-horizon training report (BNB)",
        f"Config: SEQ_LEN={SEQ_LEN}, BATCH={BATCH}, UNITS={UNITS1}/{UNITS2}, EPOCHS={EPOCHS}",
        f"Data samples: total_seq={n}, train={len(Xtr)}, val={len(Xv)}",
        ""
    ]
    for i, h in enumerate(HORIZONS):
        lines.append(f"{h}: RMSE={rmse_list[i]:.6f}, DIR_ACC={acc_list[i]:.4f}")
    lines.append(f"\nBest model saved: {ckpt}")
    (OUT_DIR / "training_report.txt").write_text("\n".join(lines))
    print("\n".join(lines))

if __name__ == "__main__":
    try:
        run()
    except Exception:
        traceback.print_exc()
        raise
