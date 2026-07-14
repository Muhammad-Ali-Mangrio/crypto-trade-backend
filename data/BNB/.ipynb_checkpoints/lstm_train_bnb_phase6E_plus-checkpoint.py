"""
Phase-6E trainer — BNBUSDT (improved accuracy + stability)
------------------------------------------------------------
- Focused horizons: 1h, 6h, 12h, 24h
- Weighted multi-task GRU (regression + classification)
- Weighted custom loss (fixed reload issue)
- Optimized for CPU
- Outputs:
    models/BNBUSDT/BNBUSDT_phase6E_plus/best_model.h5
    models/BNBUSDT/BNBUSDT_phase6E_plus/scaler_and_cols.pkl
    models/BNBUSDT/BNBUSDT_phase6E_plus/training_report.txt
    models/BNBUSDT/BNBUSDT_phase6E_plus/training_history.csv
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

# ==== CONFIG ====
DATA_FILE = Path("datasets/processed/BNBUSDT/processed_phase4/BNBUSDT_phase4.parquet")
OUT_DIR = Path("models/BNBUSDT/BNBUSDT_phase6E_plus")
OUT_DIR.mkdir(parents=True, exist_ok=True)

HORIZONS = ["1h", "6h", "12h", "24h"]
HORIZON_LOSS_WEIGHTS = np.array([1.6, 1.3, 1.0, 0.9], dtype=np.float32)

CFG = {
    "SEQ_LEN": 64,
    "BATCH": 8,
    "UNITS1": 64,
    "UNITS2": 32,
    "EPOCHS": 60,
    "LR": 1e-4
}

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)


# ==== LOAD DATA ====
def load_df(path=DATA_FILE):
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run feature generation first.")
    return pd.read_parquet(path)


def prepare_xy(df, seq_len):
    tscols = [c for c in df.columns if "timestamp" in c.lower() or "open_time" in c.lower()]
    df = df.drop(columns=tscols, errors="ignore")

    target_pct_cols = [f"target_pct_{h}" for h in HORIZONS]
    dir_cols = [f"dir_{h}" for h in HORIZONS]
    feature_cols = [c for c in df.columns if c not in (target_pct_cols + dir_cols)]

    X_all = df[feature_cols].astype(np.float32).values
    Y_reg_all = df[target_pct_cols].astype(np.float32).values
    Y_dir_all = df[dir_cols].astype(np.float32).values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_all).astype(np.float32)

    Xs, Yreg, Ydir = [], [], []
    n = len(X_scaled)
    for i in range(n - seq_len):
        Xs.append(X_scaled[i:i + seq_len])
        Yreg.append(Y_reg_all[i + seq_len])
        Ydir.append(Y_dir_all[i + seq_len])

    Xs, Yreg, Ydir = np.array(Xs), np.array(Yreg), np.array(Ydir)
    return Xs, Yreg, Ydir, scaler, feature_cols


# ==== CUSTOM LOSSES ====
def weighted_mse(weights):
    w = tf.constant(weights.reshape((1, -1)), dtype=tf.float32)

    def loss(y_true, y_pred):
        per = tf.math.squared_difference(y_true, y_pred)
        weighted = per * w
        return tf.reduce_mean(weighted)

    return loss


def weighted_bce(weights):
    w = tf.constant(weights.reshape((1, -1)), dtype=tf.float32)

    def loss(y_true, y_pred):
        eps = 1e-7
        y_pred = tf.clip_by_value(y_pred, eps, 1.0 - eps)
        per = -(y_true * tf.math.log(y_pred) + (1 - y_true) * tf.math.log(1 - y_pred))
        weighted = per * w
        return tf.reduce_mean(weighted)

    return loss


# ==== MODEL BUILDER ====
def build_model(n_features, n_horizons, units1, units2, lr):
    inp = tf.keras.Input(shape=(None, n_features))
    x = tf.keras.layers.GRU(units1, return_sequences=True, activation="tanh")(inp)
    x = tf.keras.layers.Dropout(0.25)(x)
    x = tf.keras.layers.GRU(units2, activation="tanh")(x)
    x = tf.keras.layers.LayerNormalization()(x)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.2)(x)

    reg_out = tf.keras.layers.Dense(n_horizons, activation="linear", name="regression")(x)
    clf_out = tf.keras.layers.Dense(n_horizons, activation="sigmoid", name="classification")(x)

    model = tf.keras.Model(inputs=inp, outputs=[reg_out, clf_out])
    opt = tf.keras.optimizers.Adam(learning_rate=lr, clipnorm=1.0)

    model.compile(
        optimizer=opt,
        loss={
            "regression": weighted_mse(HORIZON_LOSS_WEIGHTS),
            "classification": weighted_bce(HORIZON_LOSS_WEIGHTS),
        },
        loss_weights={"regression": 1.0, "classification": 0.8},
        metrics={"classification": "accuracy"},
    )
    return model


# ==== EVALUATION ====
def evaluate_model(model, X_val, yv_reg, yv_dir):
    preds = model.predict(X_val, verbose=0)
    pred_reg, pred_clf = preds[0], preds[1]
    rmse_list, acc_list = [], []
    for i in range(len(HORIZONS)):
        rmse = mean_squared_error(yv_reg[:, i], pred_reg[:, i], squared=False)
        acc = accuracy_score(yv_dir[:, i], (pred_clf[:, i] >= 0.5).astype(int))
        rmse_list.append(rmse)
        acc_list.append(acc)
    return rmse_list, acc_list


# ==== TRAINER ====
def run_training(CFG):
    print(f"\n📌 Training Config: {CFG}")
    df = load_df()
    X, Yreg, Ydir, scaler, feature_cols = prepare_xy(df, CFG["SEQ_LEN"])
    n = len(X)
    split = int(0.85 * n)
    Xtr, Xv = X[:split], X[split:]
    ytr_reg, yv_reg = Yreg[:split], Yreg[split:]
    ytr_dir, yv_dir = Ydir[:split], Ydir[split:]

    print(f"Data: Train={Xtr.shape}, Val={Xv.shape}")

    train_ds = (
        tf.data.Dataset.from_tensor_slices((Xtr, {"regression": ytr_reg, "classification": ytr_dir}))
        .shuffle(2000)
        .batch(CFG["BATCH"])
        .prefetch(tf.data.AUTOTUNE)
    )

    val_ds = (
        tf.data.Dataset.from_tensor_slices((Xv, {"regression": yv_reg, "classification": yv_dir}))
        .batch(CFG["BATCH"])
        .prefetch(tf.data.AUTOTUNE)
    )

    model = build_model(X.shape[2], len(HORIZONS), CFG["UNITS1"], CFG["UNITS2"], CFG["LR"])

    cbs = [
        tf.keras.callbacks.ModelCheckpoint(str(OUT_DIR / "best_model.h5"), monitor="val_loss", save_best_only=True, verbose=1),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6, verbose=1),
    ]

    hist = model.fit(train_ds, validation_data=val_ds, epochs=CFG["EPOCHS"], callbacks=cbs, verbose=1)

    # save history and scaler
    pd.DataFrame(hist.history).to_csv(OUT_DIR / "training_history.csv", index=False)
    joblib.dump({"scaler": scaler, "feature_cols": feature_cols, "seq_len": CFG["SEQ_LEN"]},
                OUT_DIR / "scaler_and_cols.pkl")

    # reload model safely (fix for custom loss)
    best = tf.keras.models.load_model(
        str(OUT_DIR / "best_model.h5"),
        custom_objects={
            "loss": weighted_mse(HORIZON_LOSS_WEIGHTS),
            "weighted_mse": weighted_mse(HORIZON_LOSS_WEIGHTS),
            "weighted_bce": weighted_bce(HORIZON_LOSS_WEIGHTS),
        },
    )

    rmse_list, acc_list = evaluate_model(best, Xv, yv_reg, yv_dir)

    # report
    lines = []
    lines.append("Phase-6E training report")
    lines.append(f"Config: {CFG}")
    lines.append(f"Data samples: total_seq={n}, train={len(Xtr)}, val={len(Xv)}\n")
    lines.append("Per-horizon validation metrics:")
    for i, h in enumerate(HORIZONS):
        lines.append(f"{h}: RMSE={rmse_list[i]:.6f}, DIR_ACC={acc_list[i]:.4f}")
    lines.append(f"\nBest model saved: {OUT_DIR/'best_model.h5'}")

    (OUT_DIR / "training_report.txt").write_text("\n".join(lines))
    print("\n✅ Training Finished — Report:\n" + "\n".join(lines))


def try_with_fallbacks():
    try:
        run_training(CFG)
    except tf.errors.ResourceExhaustedError:
        print("⚠️ OOM on default config — reducing model size...")
        fallback = CFG.copy()
        fallback.update({"SEQ_LEN": 48, "BATCH": 4, "UNITS1": 48, "UNITS2": 24, "EPOCHS": 40})
        run_training(fallback)
    except Exception:
        print("❌ Failed Training:")
        traceback.print_exc()


if __name__ == "__main__":
    try_with_fallbacks()
