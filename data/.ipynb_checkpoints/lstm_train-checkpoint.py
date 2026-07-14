# data/lstm_train.py
"""
Train script (BTCUSDT only - Phase1 stable).
Saves:
 - models/BTCUSDT/best_model/      (SavedModel folder)
 - models/BTCUSDT/best_model.h5    (HDF5 copy)
 - models/BTCUSDT/scaler.pkl
 - models/BTCUSDT/training_report.csv
 - models/BTCUSDT/training_report.txt
"""

import os
from pathlib import Path
import time
import traceback
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Conv1D, Dense, Dropout, Bidirectional, LSTM, GRU,
    GlobalAveragePooling1D, concatenate
)
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

# ---------- CONFIG ----------
PROC = Path("datasets/processed")
MODELS = Path("models")
MODELS.mkdir(parents=True, exist_ok=True)

SYMBOL = "BTCUSDT"   # Only BTCUSDT for this check
PARQUET_FILE = PROC / f"{SYMBOL}_multi.parquet"

ANCHOR_TF = "15m"
HORIZON_NAMES = ["15m","1h","6h","12h","24h"]
TARGET_COLS = [f"target_{h}" for h in HORIZON_NAMES]

# Memory-conscious defaults (you can tweak)
SEQ_LEN = 64           # 64 x 15m = 16 hours lookback (low-memory)
BATCH_SIZE = 4
EPOCHS = 80
PATIENCE = 6
VAL_SPLIT = 0.12
LEARNING_RATE = 7e-4

# Fallback (if OOM)
FALLBACK = {
    "SEQ_LEN": 48,
    "BATCH_SIZE": 2,
    "CONV_FILTERS": 8,
    "LSTM_UNITS": 16,
    "GRU_UNITS": 8
}

# Model sizes (primary)
CONV_FILTERS = 16
LSTM_UNITS = 32
GRU_UNITS = 16

# ---------- UTILITIES ----------
def load_parquet(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Missing processed parquet: {path}")
    df = pd.read_parquet(path)
    return df

def prepare_xy(df: pd.DataFrame, seq_len: int):
    # choose numeric features only (drop target columns)
    feats = df.drop(columns=TARGET_COLS, errors="ignore").select_dtypes(include=[np.number]).fillna(0)
    if feats.shape[0] < seq_len + 1:
        return None, None, None, None

    # regression targets (future absolute prices)
    y_reg = df[TARGET_COLS].values.astype(np.float32)
    current = df[f"{ANCHOR_TF}_close"].values.astype(np.float32)
    # binary direction: future price > current
    y_clf = (y_reg > current.reshape(-1,1)).astype(np.float32)

    scaler = StandardScaler()
    Xs = scaler.fit_transform(feats.values.astype(np.float32))

    X_list, Yreg_list, Yclf_list = [], [], []
    # sliding windows
    for i in range(len(Xs) - seq_len):
        X_list.append(Xs[i:i+seq_len])
        Yreg_list.append(y_reg[i+seq_len])
        Yclf_list.append(y_clf[i+seq_len])

    X = np.array(X_list, dtype=np.float32)
    Yreg = np.array(Yreg_list, dtype=np.float32)
    Yclf = np.array(Yclf_list, dtype=np.float32)
    return X, Yreg, Yclf, scaler

def build_model(n_features:int, seq_len:int, conv_filters=CONV_FILTERS, lstm_units=LSTM_UNITS, gru_units=GRU_UNITS, lr=LEARNING_RATE):
    inp = Input(shape=(seq_len, n_features))
    x = Conv1D(conv_filters, 3, activation="relu", padding="same")(inp)
    x = Dropout(0.15)(x)
    x = Bidirectional(LSTM(lstm_units, return_sequences=True))(x)
    x = Dropout(0.15)(x)
    x = GRU(gru_units)(x)
    x = Dropout(0.15)(x)

    gap = GlobalAveragePooling1D()(inp)
    merged = concatenate([x, gap])
    dense = Dense(max(64, conv_filters*4), activation="relu")(merged)
    dense = Dropout(0.15)(dense)

    reg_out = Dense(len(HORIZON_NAMES), activation="linear", name="regression")(dense)
    clf_out = Dense(len(HORIZON_NAMES), activation="sigmoid", name="classification")(dense)

    model = Model(inputs=inp, outputs=[reg_out, clf_out])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss={"regression":"mse", "classification":"binary_crossentropy"},
        loss_weights={"regression":1.0, "classification":0.8},
        metrics={"classification":"accuracy"}
    )
    return model

def direction_accuracy(y_true_binary, y_pred_probs):
    # y_true_binary: (N, H) {0,1}, y_pred_probs: same shape
    pred_dirs = (y_pred_probs >= 0.5).astype(int)
    correct = (pred_dirs == y_true_binary).astype(int)
    # accuracy per horizon
    acc_per_h = correct.mean(axis=0)
    overall = correct.mean()
    return overall, acc_per_h

# ---------- TRAIN WITH RETRY ON OOM ----------
def train():
    start_time = time.time()
    df = load_parquet(PARQUET_FILE)
    # primary config
    seq_len = SEQ_LEN
    batch = BATCH_SIZE
    conv_filters = CONV_FILTERS
    lstm_units = LSTM_UNITS
    gru_units = GRU_UNITS

    attempt = 0
    while True:
        attempt += 1
        print(f"\n🔁 TRAIN ATTEMPT {attempt}: seq_len={seq_len}, batch={batch}, conv={conv_filters}, lstm={lstm_units}, gru={gru_units}")
        X, Yreg, Yclf, scaler = prepare_xy(df, seq_len)
        if X is None or len(X) == 0:
            print("❌ Not enough data to prepare sequences with seq_len=", seq_len)
            return

        split_idx = int((1 - VAL_SPLIT) * len(X))
        X_train, X_val = X[:split_idx], X[split_idx:]
        yreg_train, yreg_val = Yreg[:split_idx], Yreg[split_idx:]
        yclf_train, yclf_val = Yclf[:split_idx], Yclf[split_idx:]

        print(f"Samples -> train: {len(X_train)}  val: {len(X_val)}  features: {X.shape[2]}")

        model = build_model(X.shape[2], seq_len, conv_filters, lstm_units, gru_units)
        out_dir = MODELS / SYMBOL
        out_dir.mkdir(parents=True, exist_ok=True)

        # checkpoint as TensorFlow SavedModel folder
        ckpt_folder = str(out_dir / "best_model")
        checkpoint = ModelCheckpoint(ckpt_folder, save_best_only=True, monitor="val_loss", save_format="tf")
        earlystop = EarlyStopping(monitor="val_loss", patience=PATIENCE, restore_best_weights=True)
        reduce_lr = ReduceLROnPlateau(monitor="val_loss", factor=0.6, patience=3, min_lr=1e-7)

        try:
            history = model.fit(
                X_train, {"regression": yreg_train, "classification": yclf_train},
                validation_data=(X_val, {"regression": yreg_val, "classification": yclf_val}),
                epochs=EPOCHS,
                batch_size=batch,
                callbacks=[checkpoint, earlystop, reduce_lr],
                verbose=1
            )

            # Save scaler
            joblib.dump(scaler, out_dir / "scaler.pkl")

            # Also save HDF5 copy (safe cross-version format)
            h5_path = out_dir / "best_model.h5"
            try:
                model.save(str(h5_path), save_format="h5")
            except Exception as e:
                # sometimes saving h5 after tf savedmodel works; if not, ignore
                print("⚠️ Could not save HDF5 copy:", e)

            # Determine best epoch by min val_loss in history
            hist = history.history
            if "val_loss" in hist:
                best_epoch_idx = int(np.argmin(hist["val_loss"]))
                best_epoch = best_epoch_idx + 1
                best_val_loss = float(hist["val_loss"][best_epoch_idx])
            else:
                best_epoch = "unknown"
                best_val_loss = None

            # Load best saved model (SavedModel folder), evaluate final metrics on validation
            try:
                best_model = tf.keras.models.load_model(ckpt_folder)
            except Exception:
                best_model = model  # fallback

            # Predict on validation set to compute metrics
            preds = best_model.predict(X_val, verbose=0)
            reg_preds = preds[0]  # shape (N, H)
            clf_preds = preds[1]  # probs

            # regression errors per horizon (MAE, MAPE)
            mae_per_h = np.mean(np.abs(reg_preds - yreg_val), axis=0)
            # avoid division by zero for MAPE: use (abs((pred-true)/true)) where true>0
            denom = np.where(np.abs(yreg_val) < 1e-8, 1.0, np.abs(yreg_val))
            mape_per_h = np.mean(np.abs((reg_preds - yreg_val) / denom), axis=0) * 100.0

            # classification accuracy per horizon
            overall_dir_acc, acc_per_h = direction_accuracy(yclf_val, clf_preds)

            # Save training report CSV & TXT
            report_csv = out_dir / "training_report.csv"
            report_txt = out_dir / "training_report.txt"

            # CSV: horizon, mae, mape, dir_acc
            rows = []
            for i, h in enumerate(HORIZON_NAMES):
                rows.append({
                    "symbol": SYMBOL,
                    "horizon": h,
                    "mae": float(mae_per_h[i]),
                    "mape_pct": float(mape_per_h[i]),
                    "direction_acc": float(acc_per_h[i])
                })
            df_report = pd.DataFrame(rows)
            df_report["best_epoch"] = best_epoch
            df_report["best_val_loss"] = best_val_loss
            df_report.to_csv(report_csv, index=False)

            # TXT human readable
            with open(report_txt, "w") as f:
                f.write(f"Symbol: {SYMBOL}\n")
                f.write(f"Date: {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}\n")
                f.write(f"Best epoch (by val_loss): {best_epoch}\n")
                f.write(f"Best val_loss: {best_val_loss}\n")
                f.write(f"Seq_len: {seq_len}\n")
                f.write(f"Batch_size: {batch}\n")
                f.write(f"Fallback used: {'Yes' if attempt>1 else 'No'}\n")
                f.write("\nPer-horizon metrics:\n")
                for i, h in enumerate(HORIZON_NAMES):
                    f.write(f"  {h}: MAE={mae_per_h[i]:.6f}, MAPE%={mape_per_h[i]:.3f}, DirectionAcc={acc_per_h[i]:.4f}\n")
                f.write(f"\nOverall direction accuracy (val): {overall_dir_acc:.4f}\n")
                f.write(f"Training duration (s): {int(time.time()-start_time)}\n")

            print("\n✅ Training finished and report saved:")
            print(" -", report_csv)
            print(" -", report_txt)
            print(" - model folder:", ckpt_folder)
            print(" - h5 copy:", str(h5_path) if 'h5_path' in locals() else "n/a")
            return

        except tf.errors.ResourceExhaustedError as oom:
            print("\n❗ ResourceExhaustedError (OOM) during training. Applying fallback config and retrying.")
            traceback.print_exc()
            if attempt >= 3:
                print("❌ Reached max attempts. Aborting.")
                return
            # apply fallback settings
            seq_len = FALLBACK["SEQ_LEN"]
            batch = FALLBACK["BATCH_SIZE"]
            conv_filters = FALLBACK["CONV_FILTERS"]
            lstm_units = FALLBACK["LSTM_UNITS"]
            gru_units = FALLBACK["GRU_UNITS"]
            # continue loop
            continue
        except Exception as e:
            print("\n❌ Unexpected error during training:")
            traceback.print_exc()
            return

if __name__ == "__main__":
    train()
