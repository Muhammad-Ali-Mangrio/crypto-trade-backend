"""
train_btc_dual.py
-----------------------------------------------------------
Self-contained dual-trainer for Bitcoin price prediction.

Runs:
  1️⃣ Phase-7 Stage-1 trainer  (1-hour horizon)
  2️⃣ Phase-6E trainer         (1h/6h/12h/24h horizons)

Outputs:
  models/BTCUSDT_phase7_stage1/
  models/BTCUSDT_phase6E/
-----------------------------------------------------------
"""

import os
import traceback
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, mean_squared_error


# ==========================================================
# ================  PHASE-7 STAGE-1 TRAINER  ===============
# ==========================================================

def run_phase7_stage1():
    print("\n" + "="*80)
    print("🚀 PHASE-7 STAGE-1 TRAINING (1-hour horizon)")
    print("="*80)

    # Config
    DEFAULT_SEQ = 32
    DEFAULT_BATCH = 8
    DEFAULT_UNITS1 = 32
    DEFAULT_UNITS2 = 16
    DEFAULT_EPOCHS = 20
    HORIZON = "1h"
    SYMBOL = "BTCUSDT"

    DATA_CANDIDATES = [
        Path("datasets/processed_phase6E") / f"{SYMBOL}_phase6E.parquet",
        Path("datasets/processed_phase6C") / f"{SYMBOL}_phase6C.parquet",
        Path("datasets/processed_phase5") / f"{SYMBOL}_phase5.parquet",
        Path("datasets/processed_phase4") / f"{SYMBOL}_phase4.parquet",
        Path("datasets/processed_phase2") / f"{SYMBOL}_phase2.parquet",
    ]

    OUT_DIR = Path(f"models/{SYMBOL}_phase7_stage1")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    def find_dataset():
        for p in DATA_CANDIDATES:
            if p.exists():
                print("Using dataset:", p)
                return p
        raise FileNotFoundError("No suitable phase dataset found.")

    def load_df(path):
        return pd.read_parquet(path)

    def prepare_xy(df, seq_len=DEFAULT_SEQ):
        tscols = [c for c in df.columns if "timestamp" in c.lower()
                  or "open_time" in c.lower() or c.lower() == "date"]
        df_num = df.drop(columns=tscols, errors="ignore").copy()
        tgt_pct = f"target_pct_{HORIZON}"
        tgt_dir = f"dir_{HORIZON}"
        if tgt_pct not in df_num.columns or tgt_dir not in df_num.columns:
            raise RuntimeError(f"Missing required columns {tgt_pct} or {tgt_dir}")
        feature_cols = [c for c in df_num.columns if c not in (tgt_pct, tgt_dir)]
        X_all = df_num[feature_cols].astype(np.float32).values
        Y_reg_all = df_num[[tgt_pct]].astype(np.float32).values.flatten()
        Y_dir_all = df_num[[tgt_dir]].astype(np.float32).values.flatten()
        if len(X_all) <= seq_len:
            return None, None, None, None, None
        scaler = StandardScaler()
        Xs = scaler.fit_transform(X_all).astype(np.float32)
        X_seq, y_reg, y_dir = [], [], []
        for i in range(len(Xs) - seq_len):
            X_seq.append(Xs[i:i+seq_len])
            y_reg.append(Y_reg_all[i+seq_len])
            y_dir.append(Y_dir_all[i+seq_len])
        X_seq = np.array(X_seq, dtype=np.float32)
        y_reg = np.array(y_reg, dtype=np.float32)
        y_dir = np.array(y_dir, dtype=np.float32)
        return X_seq, y_reg, y_dir, scaler, feature_cols

    def build_model(n_features, units1=DEFAULT_UNITS1, units2=DEFAULT_UNITS2):
        inp = tf.keras.Input(shape=(None, n_features), name="input_seq")
        x = tf.keras.layers.GRU(units1, return_sequences=True, activation="tanh")(inp)
        x = tf.keras.layers.Dropout(0.15)(x)
        x = tf.keras.layers.GRU(units2, activation="tanh")(x)
        x = tf.keras.layers.Dropout(0.15)(x)
        x = tf.keras.layers.Dense(64, activation="relu")(x)
        x = tf.keras.layers.Dropout(0.12)(x)
        reg = tf.keras.layers.Dense(1, activation="linear", name="regression")(x)
        clf = tf.keras.layers.Dense(1, activation="sigmoid", name="classification")(x)
        model = tf.keras.Model(inputs=inp, outputs=[reg, clf])
        opt = tf.keras.optimizers.Adam(learning_rate=1e-4)
        model.compile(optimizer=opt,
                      loss={"regression": "mse",
                            "classification": "binary_crossentropy"},
                      loss_weights={"regression": 1.0, "classification": 0.8},
                      metrics={"classification": "accuracy"})
        return model

    try:
        data_path = find_dataset()
        df = load_df(data_path)
        X, yreg, ydir, scaler, feature_cols = prepare_xy(df, seq_len=DEFAULT_SEQ)
        if X is None:
            raise RuntimeError("Not enough rows for sequences.")
        n = len(X)
        split = int(0.85 * n)
        Xtr, Xv = X[:split], X[split:]
        ytr_reg, yv_reg = yreg[:split], yreg[split:]
        ytr_dir, yv_dir = ydir[:split], ydir[split:]
        print("Shapes ->", Xtr.shape, Xv.shape)
        train_ds = tf.data.Dataset.from_tensor_slices(
            (Xtr, {"regression": ytr_reg, "classification": ytr_dir})
        ).shuffle(2000).batch(8).prefetch(tf.data.AUTOTUNE)
        val_ds = tf.data.Dataset.from_tensor_slices(
            (Xv, {"regression": yv_reg, "classification": yv_dir})
        ).batch(8).prefetch(tf.data.AUTOTUNE)
        model = build_model(X.shape[2])
        ckpt = OUT_DIR / "best_model.h5"
        callbacks = [
            tf.keras.callbacks.ModelCheckpoint(str(ckpt), monitor="val_loss",
                                               save_best_only=True, verbose=1),
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=6,
                                             restore_best_weights=True, verbose=1),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                                 patience=3, min_lr=1e-6, verbose=1),
        ]
        hist = model.fit(train_ds, validation_data=val_ds,
                         epochs=DEFAULT_EPOCHS, callbacks=callbacks, verbose=1)
        joblib.dump({"scaler": scaler, "feature_cols": feature_cols,
                     "seq_len": DEFAULT_SEQ}, OUT_DIR / "scaler_and_cols.pkl")
        pd.DataFrame(hist.history).to_csv(OUT_DIR / "training_history.csv",
                                          index=False)
        best = tf.keras.models.load_model(str(ckpt))
        preds = best.predict(Xv, verbose=0)
        pred_reg = preds[0].flatten()
        pred_clf = preds[1].flatten()
        rmse = mean_squared_error(yv_reg, pred_reg, squared=False)
        dir_acc = accuracy_score(yv_dir, (pred_clf >= 0.5).astype(int))
        report = [
            "Stage-1 (1h) training report",
            f"Samples: total={n}, train={len(Xtr)}, val={len(Xv)}",
            f"1h RMSE_pct = {rmse:.6f}",
            f"1h DIR_ACC = {dir_acc:.4f}",
            f"Best model: {ckpt}"
        ]
        (OUT_DIR / "training_report.txt").write_text("\n".join(report))
        print("\n".join(report))
    except Exception:
        traceback.print_exc()


# ==========================================================
# ==================  PHASE-6E TRAINER  ====================
# ==========================================================

def run_phase6E():
    print("\n" + "="*80)
    print("🚀 PHASE-6E TRAINING (1h/6h/12h/24h)")
    print("="*80)

    DATA_FILE = Path("datasets/processed_phase4/BTCUSDT_phase4.parquet")
    OUT_DIR = Path("models/BTCUSDT_phase6E")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    HORIZONS = ["1h", "6h", "12h", "24h"]
    HORIZON_LOSS_WEIGHTS = np.array([1.6, 1.3, 1.0, 0.9], dtype=np.float32)

    CFG = {"SEQ_LEN": 64, "BATCH": 8, "UNITS1": 64,
           "UNITS2": 32, "EPOCHS": 60, "LR": 1e-4}
    SEED = 42
    np.random.seed(SEED)
    tf.random.set_seed(SEED)

    def load_df(path=DATA_FILE):
        if not path.exists():
            raise FileNotFoundError(f"{path} not found.")
        return pd.read_parquet(path)

    def prepare_xy(df, seq_len):
        tscols = [c for c in df.columns if "timestamp" in c.lower()
                  or "open_time" in c.lower()]
        df = df.drop(columns=tscols, errors="ignore")
        target_pct_cols = [f"target_pct_{h}" for h in HORIZONS]
        dir_cols = [f"dir_{h}" for h in HORIZONS]
        feature_cols = [c for c in df.columns
                        if c not in (target_pct_cols + dir_cols)]
        X_all = df[feature_cols].astype(np.float32).values
        Y_reg_all = df[target_pct_cols].astype(np.float32).values
        Y_dir_all = df[dir_cols].astype(np.float32).values
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_all).astype(np.float32)
        Xs, Yreg, Ydir = [], [], []
        for i in range(len(X_scaled) - seq_len):
            Xs.append(X_scaled[i:i + seq_len])
            Yreg.append(Y_reg_all[i + seq_len])
            Ydir.append(Y_dir_all[i + seq_len])
        return np.array(Xs), np.array(Yreg), np.array(Ydir), scaler, feature_cols

    def weighted_mse(weights):
        w = tf.constant(weights.reshape((1, -1)), dtype=tf.float32)
        def loss(y_true, y_pred):
            per = tf.math.squared_difference(y_true, y_pred)
            return tf.reduce_mean(per * w)
        return loss

    def weighted_bce(weights):
        w = tf.constant(weights.reshape((1, -1)), dtype=tf.float32)
        def loss(y_true, y_pred):
            eps = 1e-7
            y_pred = tf.clip_by_value(y_pred, eps, 1.0 - eps)
            per = -(y_true*tf.math.log(y_pred)+(1-y_true)*tf.math.log(1-y_pred))
            return tf.reduce_mean(per * w)
        return loss

    def build_model(n_features, n_horizons, units1, units2, lr):
        inp = tf.keras.Input(shape=(None, n_features))
        x = tf.keras.layers.GRU(units1, return_sequences=True,
                                activation="tanh")(inp)
        x = tf.keras.layers.Dropout(0.25)(x)
        x = tf.keras.layers.GRU(units2, activation="tanh")(x)
        x = tf.keras.layers.LayerNormalization()(x)
        x = tf.keras.layers.Dense(64, activation="relu")(x)
        x = tf.keras.layers.Dropout(0.2)(x)
        reg_out = tf.keras.layers.Dense(n_horizons, activation="linear",
                                        name="regression")(x)
        clf_out = tf.keras.layers.Dense(n_horizons, activation="sigmoid",
                                        name="classification")(x)
        model = tf.keras.Model(inputs=inp, outputs=[reg_out, clf_out])
        opt = tf.keras.optimizers.Adam(learning_rate=lr, clipnorm=1.0)
        model.compile(optimizer=opt,
                      loss={"regression": weighted_mse(HORIZON_LOSS_WEIGHTS),
                            "classification": weighted_bce(HORIZON_LOSS_WEIGHTS)},
                      loss_weights={"regression": 1.0, "classification": 0.8},
                      metrics={"classification": "accuracy"})
        return model

    try:
        df = load_df()
        X, Yreg, Ydir, scaler, feature_cols = prepare_xy(df, CFG["SEQ_LEN"])
        n = len(X)
        split = int(0.85 * n)
        Xtr, Xv = X[:split], X[split:]
        ytr_reg, yv_reg = Yreg[:split], Yreg[split:]
        ytr_dir, yv_dir = Ydir[:split], Ydir[split:]
        print(f"Data: Train={Xtr.shape}, Val={Xv.shape}")
        train_ds = tf.data.Dataset.from_tensor_slices(
            (Xtr, {"regression": ytr_reg, "classification": ytr_dir})
        ).shuffle(2000).batch(CFG["BATCH"]).prefetch(tf.data.AUTOTUNE)
        val_ds = tf.data.Dataset.from_tensor_slices(
            (Xv, {"regression": yv_reg, "classification": yv_dir})
        ).batch(CFG["BATCH"]).prefetch(tf.data.AUTOTUNE)
        model = build_model(X.shape[2], len(HORIZONS),
                            CFG["UNITS1"], CFG["UNITS2"], CFG["LR"])
        cbs = [
            tf.keras.callbacks.ModelCheckpoint(str(OUT_DIR / "best_model.h5"),
                                               monitor="val_loss", save_best_only=True, verbose=1),
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=10,
                                             restore_best_weights=True, verbose=1),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                                 patience=4, min_lr=1e-6, verbose=1)
        ]
        hist = model.fit(train_ds, validation_data=val_ds,
                         epochs=CFG["EPOCHS"], callbacks=cbs, verbose=1)
        pd.DataFrame(hist.history).to_csv(OUT_DIR / "training_history.csv", index=False)
        joblib.dump({"scaler": scaler, "feature_cols": feature_cols,
                     "seq_len": CFG["SEQ_LEN"]}, OUT_DIR / "scaler_and_cols.pkl")
        best = tf.keras.models.load_model(str(OUT_DIR / "best_model.h5"),
            custom_objects={
                "loss": weighted_mse(HORIZON_LOSS_WEIGHTS),
                "weighted_mse": weighted_mse(HORIZON_LOSS_WEIGHTS),
                "weighted_bce": weighted_bce(HORIZON_LOSS_WEIGHTS)
            })
        preds = best.predict(Xv, verbose=0)
        pred_reg, pred_clf = preds[0], preds[1]
        rmse_list, acc_list = [], []
        for i, h in enumerate(HORIZONS):
            rmse = mean_squared_error(yv_reg[:, i], pred_reg[:, i], squared=False)
            acc = accuracy_score(yv_dir[:, i], (pred_clf[:, i] >= 0.5).astype(int))
            rmse_list.append(rmse)
            acc_list.append(acc)
        lines = ["Phase-6E training report", f"Samples={n}"]
        for i, h in enumerate(HORIZONS):
            lines.append(f"{h}: RMSE={rmse_list[i]:.6f}, DIR_ACC={acc_list[i]:.4f}")
        (OUT_DIR / "training_report.txt").write_text("\n".join(lines))
        print("\n✅ Training Finished — Report:\n" + "\n".join(lines))
    except Exception:
        traceback.print_exc()


# ==========================================================
# ========================= MAIN ===========================
# ==========================================================

if __name__ == "__main__":
    run_phase7_stage1()
    run_phase6E()
    print("\n🎉 Both Phase-7 Stage-1 and Phase-6E trainings completed successfully!")
