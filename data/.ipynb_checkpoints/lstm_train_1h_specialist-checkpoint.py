# data/lstm_train_1h_specialist.py
"""
1-hour Specialist trainer (ensemble of 3 models, SEQ_LENs 32/48/64)
- Loads phase6C (preferred) or phase4 dataset
- Computes short-term volatility / micro-trend features (if not already present)
- Trains three Conv1D->GRU models and saves each under:
    models/BTCUSDT_1h_specialist/model_0/... model_1/... model_2/...
- Saves joint metadata: models/BTCUSDT_1h_specialist/scaler_and_cols.pkl
- Saves training_report.txt summarizing per-model DIR_ACC and RMSE
Usage:
    python -m data.lstm_train_1h_specialist
"""
import os
import traceback
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, accuracy_score

# ---- User config ----
SYMBOL = "BTCUSDT"
PHASE6C = Path("datasets/processed_phase6C") / f"{SYMBOL}_phase6C.parquet"
PHASE4 = Path("datasets/processed_phase4") / f"{SYMBOL}_phase4.parquet"
OUT_DIR = Path("models") / f"{SYMBOL}_1h_specialist"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Ensemble sequence lengths (we train 3 specialist models)
SEQ_LIST = [32, 48, 64]

HORIZON = "1h"   # specialist focuses on 1h horizon
TARGET_COL = f"target_pct_{HORIZON}"   # percent-change target (phase files should have these)
DIR_COL = f"dir_{HORIZON}"

# training hyperparams (can be tuned)
DEFAULT_CFG = {
    "BATCH": 8,
    "UNITS1": 64,
    "UNITS2": 32,
    "EPOCHS": 40,
    "LR": 1e-4,
    "DROPOUT": 0.18,
    "VAL_SPLIT": 0.15,
}

# CPU-friendly fallback reductions (applied on OOM)
FALLBACK_CFG = {
    "BATCH": 4,
    "UNITS1": 32,
    "UNITS2": 16,
    "SEQ_REDUCTION": 16,
    "EPOCHS": 20,
}

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

# ---- Helpers ----
def load_best_phase_file():
    if PHASE6C.exists():
        return pd.read_parquet(PHASE6C)
    if PHASE4.exists():
        return pd.read_parquet(PHASE4)
    raise FileNotFoundError("No phase file found: expected phase6C or phase4 processed dataset.")

def add_micro_features(df):
    # create short-term features if missing (rolling std, bollinger width, williams %R, stoch RSI, vol roc)
    df = df.copy()
    # use the 15m_close as anchor price column name; adjust if different
    if "15m_close" not in df.columns:
        raise RuntimeError("15m_close not found in dataframe columns.")
    price = df["15m_close"]
    high = df.get("15m_high", price)
    low = df.get("15m_low", price)
    vol = df.get("15m_volume", pd.Series(0, index=df.index))

    # Rolling volatility
    for w in (5, 8, 12):
        col = f"rt_std_{w}"
        if col not in df.columns:
            df[col] = price.pct_change().rolling(window=w, min_periods=1).std().fillna(0)

    # Bollinger width (20)
    if "bb_width_20" not in df.columns:
        ma20 = price.rolling(20, min_periods=1).mean()
        std20 = price.rolling(20, min_periods=1).std()
        df["bb_width_20"] = (2 * std20 / ma20).fillna(0)

    # Williams %R (14)
    if "wpr_14" not in df.columns:
        highest = high.rolling(14, min_periods=1).max()
        lowest = low.rolling(14, min_periods=1).min()
        df["wpr_14"] = ((highest - price) / (highest - lowest + 1e-9)).fillna(0)

    # Stochastic RSI-ish simplified (short windows)
    if "stochrsi_8" not in df.columns:
        diff = price.diff().fillna(0)
        up = diff.clip(lower=0).rolling(8, min_periods=1).mean()
        down = (-diff.clip(upper=0)).rolling(8, min_periods=1).mean()
        df["stochrsi_8"] = (up / (up + down + 1e-9)).fillna(0)

    # volume rate of change
    if "volroc_5" not in df.columns:
        df["volroc_5"] = vol.pct_change(5).fillna(0)

    # short momentum diffs
    for s in (1,4,8):
        col = f"close_pct_{s}"
        if col not in df.columns:
            df[col] = price.pct_change(s).fillna(0)

    df.fillna(method="ffill", inplace=True)
    df.fillna(method="bfill", inplace=True)
    df = df.dropna().reset_index(drop=True)
    return df

def prepare_xy(df, seq_len):
    # remove timestamp-like columns
    tscols = [c for c in df.columns if "timestamp" in c.lower() or "open_time" in c.lower() or c.lower() == "date"]
    df_num = df.drop(columns=tscols, errors="ignore").copy()

    if TARGET_COL not in df_num.columns or DIR_COL not in df_num.columns:
        raise RuntimeError(f"Required target columns missing: {TARGET_COL} / {DIR_COL}")

    feature_cols = [c for c in df_num.columns if c not in (f"target_{k}" for k in df_num.columns) and not c.startswith("target_") and c not in (TARGET_COL, DIR_COL) and not c.startswith("dir_")]
    # More robust: explicitly remove all target_% and dir_*
    feature_cols = [c for c in df_num.columns if not c.startswith("target_") and not c.startswith("dir_")]

    X_all = df_num[feature_cols].astype(np.float32).values
    Y_reg_all = df_num[TARGET_COL].astype(np.float32).values.reshape(-1, 1)  # single horizon
    Y_dir_all = df_num[DIR_COL].astype(np.float32).values.reshape(-1, 1)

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

def build_conv_gru(n_features, units1=64, units2=32, dropout=0.18):
    inp = tf.keras.Input(shape=(None, n_features), name="input_seq")
    x = tf.keras.layers.Conv1D(32, kernel_size=3, padding="same", activation="relu")(inp)
    x = tf.keras.layers.Dropout(dropout)(x)
    x = tf.keras.layers.GRU(units1, return_sequences=True)(x)
    x = tf.keras.layers.Dropout(dropout)(x)
    x = tf.keras.layers.GRU(units2)(x)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    x = tf.keras.layers.Dropout(dropout)(x)

    reg_out = tf.keras.layers.Dense(1, activation="linear", name="regression")(x)
    clf_out = tf.keras.layers.Dense(1, activation="sigmoid", name="classification")(x)

    model = tf.keras.Model(inputs=inp, outputs=[reg_out, clf_out])
    opt = tf.keras.optimizers.Adam(learning_rate=DEFAULT_CFG["LR"], clipnorm=1.0)
    model.compile(optimizer=opt,
                  loss={"regression": "mse", "classification": "binary_crossentropy"},
                  loss_weights={"regression": 1.0, "classification": 0.9},
                  metrics={"classification": "accuracy"})
    return model

def evaluate_model(model, X_val, yv_reg, yv_dir):
    preds = model.predict(X_val, verbose=0)
    pred_reg = preds[0].reshape(-1)
    pred_clf = preds[1].reshape(-1)
    rmse = mean_squared_error(yv_reg.reshape(-1), pred_reg, squared=False)
    dir_acc = accuracy_score(yv_dir.reshape(-1), (pred_clf >= 0.5).astype(int))
    return rmse, dir_acc

# ---- Training loop for a single config ----
def train_one(seq_len, cfg):
    batch = int(cfg["BATCH"])
    units1 = int(cfg["UNITS1"])
    units2 = int(cfg["UNITS2"])
    epochs = int(cfg["EPOCHS"])

    print(f"\n--- Training specialist (SEQ_LEN={seq_len}) ---")
    df = load_best_phase_file()
    df = add_micro_features(df)

    X, Yreg, Ydir, scaler, feature_cols = prepare_xy(df, seq_len)
    if X is None:
        raise RuntimeError(f"Not enough rows to form seq_len={seq_len}.")
    n = len(X)
    split_idx = int((1 - cfg.get("VAL_SPLIT", 0.15)) * n)
    Xtr, Xv = X[:split_idx], X[split_idx:]
    ytr_reg, yv_reg = Yreg[:split_idx], Yreg[split_idx:]
    ytr_dir, yv_dir = Ydir[:split_idx], Ydir[split_idx:]

    print("Shapes:", Xtr.shape, Xv.shape)

    train_ds = tf.data.Dataset.from_tensor_slices((Xtr, {"regression": ytr_reg, "classification": ytr_dir}))
    train_ds = train_ds.shuffle(buffer_size=min(2000, len(Xtr))).batch(batch).prefetch(tf.data.AUTOTUNE)
    val_ds = tf.data.Dataset.from_tensor_slices((Xv, {"regression": yv_reg, "classification": yv_dir})).batch(batch).prefetch(tf.data.AUTOTUNE)

    model = build_conv_gru(X.shape[2], units1, units2, dropout=cfg.get("DROPOUT", 0.18))

    model_dir = OUT_DIR / f"model_{SEQ_LIST.index(seq_len)}"
    model_dir.mkdir(parents=True, exist_ok=True)
    ckpt = model_dir / "best_model.h5"

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(str(ckpt), monitor="val_loss", save_best_only=True, verbose=1),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1)
    ]

    # Try training, with OOM fallback
    try:
        hist = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks, verbose=1)
    except (tf.errors.ResourceExhaustedError, RuntimeError, OSError) as e:
        print("OOM or runtime error during fit -> try fallback config:", str(e))
        # fallback: reduce units and batch
        fb_cfg = cfg.copy()
        fb_cfg.update(FALLBACK_CFG)
        return train_one(seq_len if seq_len > FALLBACK_CFG.get("SEQ_REDUCTION", 16) else seq_len//2, fb_cfg)

    # save scaler & features
    joblib.dump({"scaler": scaler, "feature_cols": feature_cols, "seq_len": seq_len}, model_dir / "scaler_and_cols.pkl")

    # evaluate
    best = tf.keras.models.load_model(str(ckpt))
    rmse, dir_acc = evaluate_model(best, Xv, yv_reg, yv_dir)

    # training history
    try:
        pd.DataFrame(hist.history).to_csv(model_dir / "training_history.csv", index=False)
    except Exception:
        pass

    # summary
    summary = {
        "seq_len": seq_len,
        "n_total": n,
        "n_train": len(Xtr),
        "n_val": len(Xv),
        "rmse": float(rmse),
        "dir_acc": float(dir_acc),
        "model_dir": str(model_dir)
    }
    print("Done:", summary)
    return summary

# ---- Main: train ensemble ----
def main():
    report_lines = []
    per_model_summaries = []
    for seq_len in SEQ_LIST:
        try:
            cfg = DEFAULT_CFG.copy()
            cfg["SEQ_LEN"] = seq_len
            summary = train_one(seq_len, cfg)
            per_model_summaries.append(summary)
        except Exception as e:
            print(f"Failed training seq_len={seq_len}: {e}")
            traceback.print_exc()
            per_model_summaries.append({"seq_len": seq_len, "error": str(e)})

    # Save joint metadata (scaler/cols from best model if exists)
    # pick first model that produced scaler_and_cols.pkl
    meta_saved = False
    for i in range(len(SEQ_LIST)):
        model_dir = OUT_DIR / f"model_{i}"
        meta_path = model_dir / "scaler_and_cols.pkl"
        if meta_path.exists():
            meta = joblib.load(meta_path)
            joblib.dump({"ensemble_meta": meta, "models": [str((OUT_DIR / f'model_{i}') / "best_model.h5") for i in range(len(SEQ_LIST))]}, OUT_DIR / "scaler_and_cols.pkl")
            meta_saved = True
            break

    # training report
    report_lines.append("BTCUSDT 1h specialist ensemble report")
    for s in per_model_summaries:
        report_lines.append(str(s))
    if meta_saved:
        report_lines.append(f"Ensemble meta saved: {OUT_DIR / 'scaler_and_cols.pkl'}")
    (OUT_DIR / "training_report.txt").write_text("\n".join(report_lines))
    print("\nALL DONE. Report:")
    print("\n".join(report_lines))

if __name__ == "__main__":
    main()
