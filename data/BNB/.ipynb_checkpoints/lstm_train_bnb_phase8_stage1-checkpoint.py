# data/BinanceCoin/lstm_train_bnb_phase8_stage1.py
"""
Stage-1 trainer — BNB 1-hour specialized model.
Saves:
 - models/BNBUSDT/BNBUSDT_phase8_stage1/best_model.h5
 - models/BNBUSDT/BNBUSDT_phase8_stage1/scaler_and_cols.pkl
 - models/BNBUSDT/BNBUSDT_phase8_stage1/training_history.csv
 - models/BNBUSDT/BNBUSDT_phase8_stage1/training_report.txt
"""
from pathlib import Path
import os
import traceback
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, accuracy_score

# ----------------- CONFIG -----------------
SYMBOL = "BNBUSDT"
DATA_FILE = Path("datasets/processed/BNBUSDT/processed_phase8/BNBUSDT_phase8.parquet")
OUT_DIR = Path(f"models/{SYMBOL}/{SYMBOL}_phase8_stage1")
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEQ_LEN = int(os.environ.get("SEQ_LEN", 32))
BATCH = int(os.environ.get("BATCH", 8))
UNITS1 = int(os.environ.get("UNITS1", 48))
UNITS2 = int(os.environ.get("UNITS2", 24))
EPOCHS = int(os.environ.get("EPOCHS", 40))
LR = float(os.environ.get("LR", 1e-4))
PATIENCE = int(os.environ.get("PATIENCE", 8))
VAL_SPLIT = float(os.environ.get("VAL_SPLIT", 0.15))
SEED = 42

np.random.seed(SEED)
tf.random.set_seed(SEED)

HORIZON = "1h"  # stage1 only needs 1h target

# ----------------- LOSSES -----------------
def focal_binary_loss(gamma=2.0, alpha=0.25):
    # works with logits? we use probabilities so keep it simple
    def loss(y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        eps = 1e-7
        y_pred = tf.clip_by_value(y_pred, eps, 1.0 - eps)
        p_t = tf.where(tf.equal(y_true, 1), y_pred, 1 - y_pred)
        alpha_factor = tf.where(tf.equal(y_true, 1), alpha, 1 - alpha)
        modulating_factor = tf.pow(1.0 - p_t, gamma)
        loss_val = -alpha_factor * modulating_factor * tf.math.log(p_t)
        return tf.reduce_mean(loss_val)
    return loss

# ----------------- DATA -----------------
def load_df(path=DATA_FILE):
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run create_features_bnb_phase8.py first.")
    df = pd.read_parquet(path)
    return df

def prepare_xy(df, seq_len=SEQ_LEN):
    # drop timestamps
    tscols = [c for c in df.columns if "timestamp" in c.lower() or "open_time" in c.lower() or c.lower() == "date"]
    df_num = df.drop(columns=tscols, errors="ignore").copy()

    tgt_pct = f"target_pct_{HORIZON}"
    tgt_dir = f"dir_{HORIZON}"
    if tgt_pct not in df_num.columns or tgt_dir not in df_num.columns:
        raise RuntimeError(f"Missing target columns: {tgt_pct} or {tgt_dir} in dataset.")

    feature_cols = [c for c in df_num.columns if c not in (tgt_pct, tgt_dir)]
    X_all = df_num[feature_cols].astype(np.float32).values
    y_reg_all = df_num[[tgt_pct]].astype(np.float32).values.flatten()  # shape (N,)
    y_dir_all = df_num[[tgt_dir]].astype(np.float32).values.flatten()  # shape (N,)

    if len(X_all) <= seq_len:
        return None, None, None, None, None

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_all).astype(np.float32)

    Xs, yr, yd = [], [], []
    for i in range(len(X_scaled) - seq_len):
        Xs.append(X_scaled[i:i+seq_len])
        yr.append(y_reg_all[i+seq_len])
        yd.append(y_dir_all[i+seq_len])

    return np.array(Xs, dtype=np.float32), np.array(yr, dtype=np.float32), np.array(yd, dtype=np.float32), scaler, feature_cols

# ----------------- MODEL -----------------
def build_model(n_features, units1=UNITS1, units2=UNITS2, dropout=0.18, lr=LR):
    inp = tf.keras.Input(shape=(None, n_features), name="seq_input")
    x = tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(units1, return_sequences=True, activation="tanh"))(inp)
    x = tf.keras.layers.Dropout(dropout)(x)
    x = tf.keras.layers.GRU(units2, activation="tanh")(x)
    x = tf.keras.layers.LayerNormalization()(x)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.15)(x)

    reg_out = tf.keras.layers.Dense(1, activation="linear", name="regression")(x)
    clf_out = tf.keras.layers.Dense(1, activation="sigmoid", name="classification")(x)

    model = tf.keras.Model(inputs=inp, outputs=[reg_out, clf_out])
    opt = tf.keras.optimizers.Adam(learning_rate=lr, clipnorm=1.0)
    model.compile(
        optimizer=opt,
        loss={"regression": "mse", "classification": focal_binary_loss(gamma=2.0, alpha=0.25)},
        loss_weights={"regression": 0.8, "classification": 1.0},
        metrics={"classification": "accuracy"}
    )
    return model

# ----------------- TRAIN -----------------
def train():
    print("📂 Loading dataset:", DATA_FILE)
    df = load_df()
    X, yreg, ydir, scaler, feature_cols = prepare_xy(df, SEQ_LEN)
    if X is None:
        raise RuntimeError("Not enough rows to form sequences — reduce SEQ_LEN or generate more data.")
    n = len(X)
    split = int((1 - VAL_SPLIT) * n)
    Xtr, Xv = X[:split], X[split:]
    ytr_reg, yv_reg = yreg[:split], yreg[split:]
    ytr_dir, yv_dir = ydir[:split], ydir[split:]

    print(f"Data shapes -> Xtr: {Xtr.shape}, Xv: {Xv.shape}")
    train_ds = tf.data.Dataset.from_tensor_slices((Xtr, {"regression": ytr_reg, "classification": ytr_dir}))
    train_ds = train_ds.shuffle(buffer_size=min(2000, len(Xtr))).batch(BATCH).prefetch(tf.data.AUTOTUNE)
    val_ds = tf.data.Dataset.from_tensor_slices((Xv, {"regression": yv_reg, "classification": yv_dir})).batch(BATCH).prefetch(tf.data.AUTOTUNE)

    model = build_model(X.shape[2])

    ckpt = OUT_DIR / "best_model.h5"
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(str(ckpt), monitor="val_loss", save_best_only=True, verbose=1),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=PATIENCE, restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1),
    ]

    hist = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=callbacks, verbose=1)

    # save artifacts
    joblib.dump({"scaler": scaler, "feature_cols": feature_cols, "seq_len": SEQ_LEN}, OUT_DIR / "scaler_and_cols.pkl")
    pd.DataFrame(hist.history).to_csv(OUT_DIR / "training_history.csv", index=False)

    # evaluate using best saved weights
    best = tf.keras.models.load_model(str(ckpt), compile=False)
    preds = best.predict(Xv, verbose=0)
    pred_reg = preds[0].flatten()
    pred_clf = preds[1].flatten()
    rmse = mean_squared_error(yv_reg, pred_reg, squared=False)
    dir_acc = accuracy_score(yv_dir, (pred_clf >= 0.5).astype(int))

    lines = [
        "Stage-1 (1h) training report",
        f"Config: SEQ_LEN={SEQ_LEN}, BATCH={BATCH}, UNITS={UNITS1}/{UNITS2}, EPOCHS={EPOCHS}, LR={LR}",
        f"Samples: total={n}, train={len(Xtr)}, val={len(Xv)}",
        f"1h RMSE_pct = {rmse:.6f}",
        f"1h DIR_ACC = {dir_acc:.4f}",
        f"Best model: {ckpt}"
    ]
    (OUT_DIR / "training_report.txt").write_text("\n".join(lines))
    print("\n".join(lines))

def try_run():
    try:
        train()
    except tf.errors.ResourceExhaustedError:
        print("⚠️ OOM encountered — try lowering SEQ_LEN/BATCH/UNITS and re-run.")
    except Exception:
        traceback.print_exc()
        raise

if __name__ == "__main__":
    try_run()
