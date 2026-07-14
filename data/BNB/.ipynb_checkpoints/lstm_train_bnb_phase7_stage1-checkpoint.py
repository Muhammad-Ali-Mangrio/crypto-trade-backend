"""
Stage-1 trainer — short-term GRU specialized for 1-hour direction/confidence.

Saves:
 - models/BNBUSDT/BNBUSDT_phase7_stage1/best_model.h5
 - models/BNBUSDT/BNBUSDT_phase7_stage1/scaler_and_cols.pkl
 - models/BNBUSDT/BNBUSDT_phase7_stage1/training_history.csv
"""

import os, traceback
from pathlib import Path
import numpy as np, pandas as pd, joblib, tensorflow as tf
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, mean_squared_error

# ===== CONFIG =====
HORIZON = "1h"
SYMBOL = "BNBUSDT"

CONFIG = {
    "SEQ_LEN": 48,          # 12h lookback (15m data)
    "BATCH": 4,
    "UNITS1": 48,
    "UNITS2": 24,
    "EPOCHS": 40,
    "LR": 2e-4,
    "DROPOUT": 0.2,
    "VAL_SPLIT": 0.15
}

DATA_CANDIDATES = [
    Path("datasets/processed/BNB/processed_phase6E") / f"{SYMBOL}_phase6E.parquet",
    Path("datasets/processed/BNB/processed_phase6C") / f"{SYMBOL}_phase6C.parquet",
    Path("datasets/processed/BNB/processed_phase5") / f"{SYMBOL}_phase5.parquet",
    Path("datasets/processed/BNB/processed_phase4") / f"{SYMBOL}_phase4.parquet",
]

OUT_DIR = Path(f"models/{SYMBOL}/{SYMBOL}_phase7_stage1")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ===== Utilities =====
def find_dataset():
    for p in DATA_CANDIDATES:
        if p.exists():
            print("✅ Using dataset:", p)
            return p
    raise FileNotFoundError("No suitable dataset found for BNB Phase-7 Stage-1.")

def load_df(path): return pd.read_parquet(path)

def prepare_xy(df, seq_len):
    tscols = [c for c in df.columns if "timestamp" in c.lower() or "date" in c.lower()]
    df = df.drop(columns=tscols, errors="ignore")

    tgt_pct = f"target_pct_{HORIZON}"
    tgt_dir = f"dir_{HORIZON}"
    if tgt_pct not in df or tgt_dir not in df:
        raise RuntimeError(f"Missing {tgt_pct}/{tgt_dir} in dataset")

    features = [c for c in df.columns if c not in (tgt_pct, tgt_dir)]
    X = df[features].astype(np.float32).values
    y_reg = df[tgt_pct].astype(np.float32).values
    y_dir = df[tgt_dir].astype(np.float32).values

    if len(X) <= seq_len: return None, None, None, None, None
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    X_seq, y_r, y_d = [], [], []
    for i in range(len(Xs) - seq_len):
        X_seq.append(Xs[i:i+seq_len])
        y_r.append(y_reg[i+seq_len])
        y_d.append(y_dir[i+seq_len])
    return np.array(X_seq), np.array(y_r), np.array(y_d), scaler, features

# ===== Focal loss for classification (optional) =====
def focal_loss(alpha=0.25, gamma=2.0):
    def loss(y_true, y_pred):
        bce = tf.keras.backend.binary_crossentropy(y_true, y_pred)
        pt = tf.where(tf.equal(y_true, 1), y_pred, 1 - y_pred)
        return alpha * tf.pow(1. - pt, gamma) * bce
    return loss

# ===== Model =====
def build_model(n_features):
    inp = tf.keras.Input(shape=(None, n_features))
    x = tf.keras.layers.GRU(CONFIG["UNITS1"], return_sequences=True, activation="tanh")(inp)
    x = tf.keras.layers.Dropout(CONFIG["DROPOUT"])(x)
    x = tf.keras.layers.GRU(CONFIG["UNITS2"], activation="tanh")(x)
    x = tf.keras.layers.Dropout(CONFIG["DROPOUT"])(x)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    x = tf.keras.layers.Dropout(CONFIG["DROPOUT"])(x)

    reg = tf.keras.layers.Dense(1, activation="linear", name="regression")(x)
    clf = tf.keras.layers.Dense(1, activation="sigmoid", name="classification")(x)

    model = tf.keras.Model(inputs=inp, outputs=[reg, clf])
    opt = tf.keras.optimizers.Adam(learning_rate=CONFIG["LR"])
    model.compile(
        optimizer=opt,
        loss={"regression": "mse", "classification": focal_loss()},
        loss_weights={"regression": 0.8, "classification": 1.2},
        metrics={"classification": "accuracy"},
    )
    return model

# ===== Training =====
def run():
    path = find_dataset()
    df = load_df(path)
    X, y_r, y_d, scaler, feats = prepare_xy(df, CONFIG["SEQ_LEN"])
    if X is None:
        raise RuntimeError("Not enough rows to form sequences.")

    n = len(X)
    split = int((1 - CONFIG["VAL_SPLIT"]) * n)
    Xtr, Xv = X[:split], X[split:]
    ytr_r, yv_r = y_r[:split], y_r[split:]
    ytr_d, yv_d = y_d[:split], y_d[split:]

    print("Shapes ->", Xtr.shape, Xv.shape)

    train_ds = (
        tf.data.Dataset.from_tensor_slices((Xtr, {"regression": ytr_r, "classification": ytr_d}))
        .shuffle(2000).batch(CONFIG["BATCH"]).prefetch(tf.data.AUTOTUNE)
    )
    val_ds = (
        tf.data.Dataset.from_tensor_slices((Xv, {"regression": yv_r, "classification": yv_d}))
        .batch(CONFIG["BATCH"]).prefetch(tf.data.AUTOTUNE)
    )

    model = build_model(X.shape[2])
    ckpt = OUT_DIR / "best_model.h5"
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(str(ckpt), monitor="val_loss", save_best_only=True, verbose=1),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6, verbose=1),
    ]

    hist = model.fit(train_ds, validation_data=val_ds, epochs=CONFIG["EPOCHS"], callbacks=callbacks, verbose=1)
    pd.DataFrame(hist.history).to_csv(OUT_DIR / "training_history.csv", index=False)
    joblib.dump({"scaler": scaler, "feature_cols": feats, "seq_len": CONFIG["SEQ_LEN"]}, OUT_DIR / "scaler_and_cols.pkl")

    best = tf.keras.models.load_model(str(ckpt), custom_objects={"loss": focal_loss()})
    pred_r, pred_c = best.predict(Xv, verbose=0)
    rmse = mean_squared_error(yv_r, pred_r.flatten(), squared=False)
    acc = accuracy_score(yv_d, (pred_c.flatten() >= 0.5).astype(int))

    report = [
        "Stage-1 (1h) training report",
        f"Config: {CONFIG}",
        f"Samples: total={n}, train={len(Xtr)}, val={len(Xv)}",
        f"1h RMSE_pct = {rmse:.6f}",
        f"1h DIR_ACC = {acc:.4f}",
        f"Best model: {ckpt}"
    ]
    (OUT_DIR / "training_report.txt").write_text("\n".join(report))
    print("\n".join(report))

if __name__ == "__main__":
    try:
        run()
    except tf.errors.ResourceExhaustedError:
        print("⚠️ OOM. Try reducing SEQ_LEN/BATCH.")
    except Exception:
        traceback.print_exc()
        raise
