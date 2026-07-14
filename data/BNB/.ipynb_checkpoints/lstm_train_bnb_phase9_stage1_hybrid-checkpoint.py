# data/BinanceCoin/lstm_train_bnb_phase9_stage1_hybrid.py
"""
Phase-9 Stage-1 trainer (1h specialist) for BNBUSDT.
Model: small Conv1D -> GRU hybrid, focal loss for classification, MSE for regression.
Saves:
  models/BNBUSDT/BNBUSDT_phase9_stage1/best_model.h5
  models/BNBUSDT/BNBUSDT_phase9_stage1/scaler_and_cols.pkl
  models/BNBUSDT/BNBUSDT_phase9_stage1/training_history.csv
  models/BNBUSDT/BNBUSDT_phase9_stage1/training_report.txt

Usage:
  python -m data.BinanceCoin.lstm_train_bnb_phase9_stage1_hybrid
"""
import os, traceback
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, mean_squared_error

# ---- Config ----
DATA_FILE = Path("datasets/processed/BNBUSDT/processed_phase9/BNBUSDT_phase9.parquet")
OUT_DIR = Path("models/BNBUSDT/BNBUSDT_phase9_stage1")
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEQ_LEN = int(os.environ.get("SEQ_LEN", 32))       # short lookback
BATCH = int(os.environ.get("BATCH", 8))
UNITS1 = int(os.environ.get("UNITS1", 48))
UNITS2 = int(os.environ.get("UNITS2", 24))
EPOCHS = int(os.environ.get("EPOCHS", 40))
LR = float(os.environ.get("LR", 1e-4))
HORIZON = "1h"

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)


# ---- Utilities ----
def load_df(path=DATA_FILE):
    if not path.exists():
        raise FileNotFoundError(f"Phase9 file not found: {path} — run create_features_bnb_phase9.py first.")
    df = pd.read_parquet(path)
    return df

def prepare_xy(df, seq_len=SEQ_LEN):
    # drop timestamp-like columns
    tscols = [c for c in df.columns if "timestamp" in c.lower() or "open_time" in c.lower() or c.lower()=="date"]
    df_num = df.drop(columns=tscols, errors="ignore").copy()

    tgt_pct = f"target_pct_{HORIZON}"
    tgt_dir = f"dir_{HORIZON}"
    if tgt_pct not in df_num.columns or tgt_dir not in df_num.columns:
        raise RuntimeError(f"Missing required columns: {tgt_pct} or {tgt_dir}")

    feature_cols = [c for c in df_num.columns if c not in (tgt_pct, tgt_dir)]
    X_all = df_num[feature_cols].astype(np.float32).values
    y_reg_all = df_num[[tgt_pct]].astype(np.float32).values  # shape (N,1)
    y_dir_all = df_num[[tgt_dir]].astype(np.float32).values  # shape (N,1)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_all).astype(np.float32)

    Xs, Yreg, Ydir = [], [], []
    n = len(X_scaled)
    for i in range(n - seq_len):
        Xs.append(X_scaled[i:i + seq_len])
        Yreg.append(y_reg_all[i + seq_len])
        Ydir.append(y_dir_all[i + seq_len])
    Xs = np.array(Xs, dtype=np.float32)
    Yreg = np.array(Yreg, dtype=np.float32)
    Ydir = np.array(Ydir, dtype=np.float32)
    return Xs, Yreg, Ydir, scaler, feature_cols

# ---- Losses ----
def mse_loss(y_true, y_pred):
    return tf.reduce_mean(tf.square(y_true - y_pred))

def binary_focal_loss(gamma=2.0, alpha=0.25):
    def loss(y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
        p_t = tf.where(tf.equal(y_true, 1), y_pred, 1 - y_pred)
        alpha_t = tf.where(tf.equal(y_true, 1), alpha, 1 - alpha)
        loss_val = -alpha_t * tf.pow(1 - p_t, gamma) * tf.math.log(p_t)
        return tf.reduce_mean(loss_val)
    return loss

# ---- Model builder (Conv1D -> GRU hybrid) ----
def build_model(n_features, units1=UNITS1, units2=UNITS2, lr=LR, dropout=0.18):
    inp = tf.keras.Input(shape=(None, n_features), name="seq_in")
    x = tf.keras.layers.Conv1D(filters=32, kernel_size=3, padding="causal", activation="relu")(inp)
    x = tf.keras.layers.Conv1D(filters=32, kernel_size=3, padding="causal", activation="relu")(x)
    x = tf.keras.layers.Dropout(dropout)(x)
    x = tf.keras.layers.GRU(units1, return_sequences=True)(x)
    x = tf.keras.layers.GRU(units2)(x)
    x = tf.keras.layers.LayerNormalization()(x)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.12)(x)

    reg_out = tf.keras.layers.Dense(1, activation="linear", name="regression")(x)
    clf_out = tf.keras.layers.Dense(1, activation="sigmoid", name="classification")(x)

    model = tf.keras.Model(inputs=inp, outputs=[reg_out, clf_out])
    opt = tf.keras.optimizers.Adam(learning_rate=lr, clipnorm=1.0)
    model.compile(
        optimizer=opt,
        loss={"regression": mse_loss, "classification": binary_focal_loss(gamma=2.0, alpha=0.25)},
        loss_weights={"regression": 1.0, "classification": 1.0},
        metrics={"classification": "accuracy"}
    )
    return model

# ---- Cyclical learning rate callback (simple triangular) ----
class CyclicalLR(tf.keras.callbacks.Callback):
    def __init__(self, base_lr, max_lr, step_size):
        super().__init__()
        self.base_lr = base_lr
        self.max_lr = max_lr
        self.step_size = step_size
        self.iteration = 0

    def on_train_batch_begin(self, batch, logs=None):
        cycle = np.floor(1 + self.iteration / (2 * self.step_size))
        x = np.abs(self.iteration / self.step_size - 2 * cycle + 1)
        lr = self.base_lr + (self.max_lr - self.base_lr) * max(0, (1 - x))
        tf.keras.backend.set_value(self.model.optimizer.lr, lr)
        self.iteration += 1

# ---- Train/eval runner ----
def run():
    print("📂 Loading Phase-9 dataset:", DATA_FILE)
    df = load_df()
    X, yreg, ydir, scaler, feature_cols = prepare_xy(df, SEQ_LEN)
    if X is None or len(X) == 0:
        raise RuntimeError("Not enough rows to form sequences; reduce SEQ_LEN or produce more data.")
    n = len(X)
    split = int(0.85 * n)
    Xtr, Xv = X[:split], X[split:]
    ytr_reg, yv_reg = yreg[:split], yreg[split:]
    ytr_dir, yv_dir = ydir[:split], ydir[split:]

    # compute class weights for binary classification
    pos = np.sum(ytr_dir == 1)
    neg = np.sum(ytr_dir == 0)
    pos = float(pos)
    neg = float(neg)
    total = pos + neg
    weight_for_0 = (1.0 / neg) * (total) / 2.0 if neg > 0 else 1.0
    weight_for_1 = (1.0 / pos) * (total) / 2.0 if pos > 0 else 1.0
    class_weight = {0: weight_for_0, 1: weight_for_1}
    print(f"Data shapes -> Xtr: {Xtr.shape}, Xv: {Xv.shape}; class weights: {class_weight}")

    train_ds = tf.data.Dataset.from_tensor_slices((Xtr, {"regression": ytr_reg, "classification": ytr_dir}))
    train_ds = train_ds.shuffle(2000).batch(BATCH).prefetch(tf.data.AUTOTUNE)
    val_ds = tf.data.Dataset.from_tensor_slices((Xv, {"regression": yv_reg, "classification": yv_dir})).batch(BATCH).prefetch(tf.data.AUTOTUNE)

    model = build_model(X.shape[2], UNITS1, UNITS2, LR)
    ckpt = OUT_DIR / "best_model.h5"
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(str(ckpt), monitor="val_loss", save_best_only=True, verbose=1),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1),
        CyclicalLR(base_lr=LR*0.5, max_lr=LR*3.0, step_size=200)
    ]

    print("🧠 Starting training...")
    history = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=callbacks, verbose=1)

    # save scaler and feature column names
    joblib.dump({"scaler": scaler, "feature_cols": feature_cols, "seq_len": SEQ_LEN}, OUT_DIR / "scaler_and_cols.pkl")
    pd.DataFrame(history.history).to_csv(OUT_DIR / "training_history.csv", index=False)

    # evaluate using best model
    best = tf.keras.models.load_model(str(ckpt),
        custom_objects={"mse_loss": mse_loss, "binary_focal_loss": binary_focal_loss(2.0, 0.25)})
    preds = best.predict(Xv, verbose=0)
    pred_reg = preds[0].flatten()
    pred_clf = preds[1].flatten()
    rmse = mean_squared_error(yv_reg.flatten(), pred_reg, squared=False)
    dir_acc = accuracy_score(yv_dir.flatten(), (pred_clf >= 0.5).astype(int))

    lines = [
        "Phase-9 Stage-1 (1h) report",
        f"Config: SEQ_LEN={SEQ_LEN}, BATCH={BATCH}, UNITS={UNITS1}/{UNITS2}, EPOCHS={EPOCHS}, LR={LR}",
        f"Data samples: total_seq={n}, train={len(Xtr)}, val={len(Xv)}",
        f"1h RMSE_pct = {rmse:.6f}",
        f"1h DIR_ACC = {dir_acc:.4f}",
        f"Best model: {ckpt}"
    ]
    (OUT_DIR / "training_report.txt").write_text("\n".join(lines))
    print("\n✅ Training finished. Report:\n" + "\n".join(lines))

if __name__ == "__main__":
    try:
        run()
    except Exception:
        traceback.print_exc()
        raise
