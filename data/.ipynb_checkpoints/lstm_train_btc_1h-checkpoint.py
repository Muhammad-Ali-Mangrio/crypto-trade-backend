# data/lstm_train_btc_1h.py
"""
Train a lightweight 1-hour specialist model for BTCUSDT.
Saves:
  models/BTCUSDT_1h_specialist/best_model.h5
  models/BTCUSDT_1h_specialist/scaler_and_cols.pkl
This uses the Phase-6C feature dataset (which you said exists).
"""

import os
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, accuracy_score

# CONFIG - tune these if OOM
DATA_FILE = Path("datasets/processed_phase6C/BTCUSDT_phase6C.parquet")
OUT_DIR = Path("models/BTCUSDT_1h_specialist")
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEQ_LEN = 32          # shorter for short-term sensitivity
BATCH = 8
UNITS1 = 48
UNITS2 = 24
EPOCHS = 30
LR = 2e-4
VAL_SPLIT = 0.15
HORIZON = "1h"        # single horizon target used here

np.random.seed(42)
tf.random.set_seed(42)

def load_df():
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"{DATA_FILE} not found; run create_features_phase6C first.")
    return pd.read_parquet(DATA_FILE)

def prepare_xy(df):
    # drop timestamps
    tscols = [c for c in df.columns if "timestamp" in c.lower() or "open_time" in c.lower()]
    df = df.drop(columns=tscols, errors="ignore")

    # required columns
    target_pct = f"target_pct_{HORIZON}"
    dir_col = f"dir_{HORIZON}"
    if target_pct not in df.columns or dir_col not in df.columns:
        raise RuntimeError(f"Missing '{target_pct}' or '{dir_col}' in dataset")

    feat_cols = [c for c in df.columns if c not in (target_pct, dir_col)]
    X_all = df[feat_cols].astype(np.float32).values
    y_reg_all = df[target_pct].astype(np.float32).values.reshape(-1, 1)
    y_dir_all = df[dir_col].astype(np.float32).values.reshape(-1, 1)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_all).astype(np.float32)

    Xs, Yreg, Ydir = [], [], []
    n = len(X_scaled)
    if n <= SEQ_LEN:
        return None, None, None, None, None
    for i in range(n - SEQ_LEN):
        Xs.append(X_scaled[i:i+SEQ_LEN])
        Yreg.append(y_reg_all[i+SEQ_LEN])
        Ydir.append(y_dir_all[i+SEQ_LEN])

    Xs = np.array(Xs, dtype=np.float32)
    Yreg = np.array(Yreg, dtype=np.float32)
    Ydir = np.array(Ydir, dtype=np.float32)
    return Xs, Yreg, Ydir, scaler, feat_cols

def build_model(n_feat):
    inp = tf.keras.Input(shape=(SEQ_LEN, n_feat), name="seq_in")
    x = tf.keras.layers.GRU(UNITS1, return_sequences=True)(inp)
    x = tf.keras.layers.Dropout(0.15)(x)
    x = tf.keras.layers.GRU(UNITS2)(x)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.12)(x)

    reg_out = tf.keras.layers.Dense(1, activation="linear", name="reg")(x)
    cls_out = tf.keras.layers.Dense(1, activation="sigmoid", name="cls")(x)

    model = tf.keras.Model(inputs=inp, outputs=[reg_out, cls_out])
    opt = tf.keras.optimizers.Adam(learning_rate=LR, clipnorm=1.0)
    model.compile(optimizer=opt,
                  loss={"reg": "mse", "cls": "binary_crossentropy"},
                  loss_weights={"reg": 1.0, "cls": 0.8},
                  metrics={"cls": "accuracy"})
    return model

def evaluate_model(model, Xv, yv_reg, yv_dir):
    preds = model.predict(Xv, verbose=0)
    p_reg = preds[0].reshape(-1)
    p_cls = preds[1].reshape(-1)
    rmse = mean_squared_error(yv_reg.reshape(-1), p_reg, squared=False)
    dir_acc = accuracy_score(yv_dir.reshape(-1), (p_cls >= 0.5).astype(int))
    return rmse, dir_acc

def main():
    print("📥 Loading dataset...")
    df = load_df()
    X, Yreg, Ydir, scaler, feature_cols = prepare_xy(df)
    if X is None:
        print("❌ Not enough samples for SEQ_LEN. Reduce SEQ_LEN or increase data.")
        return
    n = len(X)
    split = int((1 - VAL_SPLIT) * n)
    Xtr, Xv = X[:split], X[split:]
    ytr_reg, yv_reg = Yreg[:split], Yreg[split:]
    ytr_dir, yv_dir = Ydir[:split], Ydir[split:]

    print(f"Data shapes: Xtr={Xtr.shape}, Xv={Xv.shape}")

    model = build_model(X.shape[2])
    ckpt = OUT_DIR / "best_model.h5"
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(str(ckpt), monitor="val_loss", save_best_only=True, verbose=1),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1),
    ]

    # tf.data pipeline
    train_ds = tf.data.Dataset.from_tensor_slices((Xtr, {"reg": ytr_reg, "cls": ytr_dir})).shuffle(2000).batch(BATCH).prefetch(tf.data.AUTOTUNE)
    val_ds = tf.data.Dataset.from_tensor_slices((Xv, {"reg": yv_reg, "cls": yv_dir})).batch(BATCH).prefetch(tf.data.AUTOTUNE)

    hist = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=callbacks, verbose=1)

    # Save scaler & meta
    joblib.dump({"scaler": scaler, "feature_cols": feature_cols, "seq_len": SEQ_LEN}, OUT_DIR / "scaler_and_cols.pkl")
    pd.DataFrame(hist.history).to_csv(OUT_DIR / "training_history.csv", index=False)

    # Final evaluation on validation
    best = tf.keras.models.load_model(str(ckpt))
    rmse, dir_acc = evaluate_model(best, Xv, yv_reg, yv_dir)
    report = f"1h specialist report\nData seqs: {n}, train={len(Xtr)}, val={len(Xv)}\n1h: RMSE={rmse:.6f}, DIR_ACC={dir_acc:.4f}\nSaved: {ckpt}"
    (OUT_DIR / "training_report.txt").write_text(report)
    print("\n✅ Training finished.\n" + report)

if __name__ == "__main__":
    main()
