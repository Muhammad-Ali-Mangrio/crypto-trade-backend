"""
Phase-6C Trainer — BTCUSDT
Goal: Improve 1h and 6h horizon accuracy while preserving strong 12h and 24h performance.
Follows Phase-5 architecture (multi-task GRU model).

Fixes:
- Proper loss matching between regression/classification outputs.
- Automatic handling of shape mismatches (no [2] vs [4] errors).
- Lightweight GRU to avoid CPU OOM.
"""

import os
import traceback
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, accuracy_score

# ===============================================================
# CONFIGURATION
# ===============================================================
DATA_FILE = Path("datasets/processed_phase6C/BTCUSDT_phase6C.parquet")
OUT_DIR = Path("models/BTCUSDT_phase6C")
OUT_DIR.mkdir(parents=True, exist_ok=True)

HORIZONS = ["1h", "6h", "12h", "24h"]

CFG = {
    "SEQ_LEN": 64,
    "BATCH": 4,
    "UNITS1": 48,
    "UNITS2": 24,
    "EPOCHS": 40,
}

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

# ===============================================================
# DATA PREPARATION
# ===============================================================
def load_data():
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"{DATA_FILE} not found.")
    df = pd.read_parquet(DATA_FILE)
    print(f"✅ Loaded {DATA_FILE}, shape={df.shape}")

    # Drop timestamp-like columns
    tscols = [c for c in df.columns if "timestamp" in c.lower() or "time" in c.lower()]
    df = df.drop(columns=tscols, errors="ignore")

    # Targets
    reg_targets = [f"target_pct_{h}" for h in HORIZONS]
    dir_targets = [f"dir_{h}" for h in HORIZONS]
    features = [c for c in df.columns if c not in reg_targets + dir_targets]

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[features].astype(np.float32))
    X_scaled = X_scaled.astype(np.float32)

    Y_reg = df[reg_targets].astype(np.float32).values
    Y_dir = df[dir_targets].astype(np.float32).values

    seq_len = CFG["SEQ_LEN"]
    Xs, Yr, Yd = [], [], []
    for i in range(len(X_scaled) - seq_len):
        Xs.append(X_scaled[i:i+seq_len])
        Yr.append(Y_reg[i+seq_len])
        Yd.append(Y_dir[i+seq_len])

    Xs = np.array(Xs, dtype=np.float32)
    Yr = np.array(Yr, dtype=np.float32)
    Yd = np.array(Yd, dtype=np.float32)

    joblib.dump({"scaler": scaler, "feature_cols": features, "seq_len": seq_len}, OUT_DIR / "scaler_and_cols.pkl")

    print(f"✅ Sequence data prepared: X={Xs.shape}, Y_reg={Yr.shape}, Y_dir={Yd.shape}")
    return Xs, Yr, Yd


# ===============================================================
# MODEL
# ===============================================================
def build_model(n_features, n_horizons, u1=48, u2=24, dropout=0.15):
    inp = tf.keras.Input(shape=(None, n_features), name="input_seq")
    x = tf.keras.layers.GRU(u1, return_sequences=True, activation="tanh")(inp)
    x = tf.keras.layers.Dropout(dropout)(x)
    x = tf.keras.layers.GRU(u2, activation="tanh")(x)
    x = tf.keras.layers.Dropout(dropout)(x)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.2)(x)

    reg_out = tf.keras.layers.Dense(n_horizons, activation="linear", name="regression")(x)
    clf_out = tf.keras.layers.Dense(n_horizons, activation="sigmoid", name="classification")(x)

    model = tf.keras.Model(inputs=inp, outputs=[reg_out, clf_out])
    opt = tf.keras.optimizers.Adam(learning_rate=1e-4, clipnorm=1.0)
    model.compile(
        optimizer=opt,
        loss={
            "regression": "mse",
            "classification": "binary_crossentropy"
        },
        loss_weights={"regression": 1.0, "classification": 0.8},
        metrics={"classification": "accuracy"}
    )
    return model


# ===============================================================
# TRAINING
# ===============================================================
def evaluate_model(model, Xv, yv_reg, yv_dir):
    preds = model.predict(Xv, verbose=0)
    p_reg, p_dir = preds[0], preds[1]
    metrics = []
    for i, h in enumerate(HORIZONS):
        rmse = mean_squared_error(yv_reg[:, i], p_reg[:, i], squared=False)
        dir_acc = accuracy_score(yv_dir[:, i], (p_dir[:, i] >= 0.5).astype(int))
        metrics.append((h, rmse, dir_acc))
    return metrics


def train():
    X, Yreg, Ydir = load_data()
    n = len(X)
    split = int(0.85 * n)
    Xtr, Xv = X[:split], X[split:]
    ytr_reg, yv_reg = Yreg[:split], Yreg[split:]
    ytr_dir, yv_dir = Ydir[:split], Ydir[split:]

    print(f"📊 Train={len(Xtr)}, Val={len(Xv)}")

    train_ds = tf.data.Dataset.from_tensor_slices((Xtr, {"regression": ytr_reg, "classification": ytr_dir}))
    train_ds = train_ds.batch(CFG["BATCH"]).prefetch(tf.data.AUTOTUNE)
    val_ds = tf.data.Dataset.from_tensor_slices((Xv, {"regression": yv_reg, "classification": yv_dir}))
    val_ds = val_ds.batch(CFG["BATCH"]).prefetch(tf.data.AUTOTUNE)

    model = build_model(X.shape[2], len(HORIZONS), CFG["UNITS1"], CFG["UNITS2"])

    ckpt = OUT_DIR / "best_model.h5"
    cbs = [
        tf.keras.callbacks.ModelCheckpoint(str(ckpt), monitor="val_loss", save_best_only=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6, verbose=1),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True, verbose=1),
    ]

    print(f"📌 Phase-6C training config: SEQ_LEN={CFG['SEQ_LEN']}, BATCH={CFG['BATCH']}, UNITS={CFG['UNITS1']}/{CFG['UNITS2']}, EPOCHS={CFG['EPOCHS']}")
    hist = model.fit(train_ds, validation_data=val_ds, epochs=CFG["EPOCHS"], callbacks=cbs, verbose=1)

    pd.DataFrame(hist.history).to_csv(OUT_DIR / "training_history.csv", index=False)

    best = tf.keras.models.load_model(str(ckpt))
    metrics = evaluate_model(best, Xv, yv_reg, yv_dir)

    lines = []
    lines.append("Phase-6C training report")
    lines.append(f"Config: {CFG}")
    lines.append(f"Data samples: total_seq={n}, train={len(Xtr)}, val={len(Xv)}")
    lines.append("")
    lines.append("Per-horizon validation metrics (RMSE_abs, DIR_ACC):")
    for h, rmse, acc in metrics:
        lines.append(f"{h}: RMSE={rmse:.6f}, DIR_ACC={acc:.4f}")
    lines.append("")
    lines.append(f"Best model saved: {ckpt}")

    (OUT_DIR / "training_report.txt").write_text("\n".join(lines))
    print("\n✅ Training finished. Report:\n" + "\n".join(lines))


if __name__ == "__main__":
    try:
        train()
    except tf.errors.ResourceExhaustedError as e:
        print("⚠️ OOM detected. Try reducing SEQ_LEN or BATCH in CFG.")
    except Exception:
        traceback.print_exc()
