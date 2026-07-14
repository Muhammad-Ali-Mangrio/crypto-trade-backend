# data/lstm_train_bnb_phase7_stage1_plus.py
"""
Stage-1 Plus trainer — BNB 1-hour direction (complete script)

Features:
- SEQ_LEN=96 (≈ 24h lookback in 15m steps)
- GRU stack (64 -> 32) + small attention layer
- Balanced sample-weighting to address class imbalance
- OneCycle LR schedule (ramp up -> ramp down) callback
- CPU-friendly tf.data pipeline, model checkpointing, early stopping
- Saves:
    models/BNBUSDT/BNBUSDT_phase7_stage1_plus/best_model.h5
    models/BNBUSDT/BNBUSDT_phase7_stage1_plus/scaler_and_cols.pkl
    models/BNBUSDT/BNBUSDT_phase7_stage1_plus/training_history.csv
    models/BNBUSDT/BNBUSDT_phase7_stage1_plus/training_report.txt
- Use existing processed datasets (phase4/phase5/phase6E) if available
"""

import os
import math
import traceback
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, mean_squared_error

# ---- CONFIG ----
SYMBOL = "BNBUSDT"
OUT_DIR = Path(f"models/{SYMBOL}/{SYMBOL}_phase7_stage1_plus")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# candidate datasets in preferred order (per-currency processed folders)
DATA_CANDIDATES = [
    Path(f"datasets/processed/{SYMBOL}/processed_phase6E") / f"{SYMBOL}_phase6E.parquet",
    Path(f"datasets/processed/{SYMBOL}/processed_phase6C") / f"{SYMBOL}_phase6C.parquet",
    Path(f"datasets/processed/{SYMBOL}/processed_phase5") / f"{SYMBOL}_phase5.parquet",
    Path(f"datasets/processed/{SYMBOL}/processed_phase4") / f"{SYMBOL}_phase4.parquet",
    Path(f"datasets/processed/{SYMBOL}/processed_phase2") / f"{SYMBOL}_phase2.parquet",
]

HORIZON = "1h"  # single-horizon stage-1
SEQ_LEN = int(os.environ.get("SEQ_LEN", 96))   # default 96
BATCH = int(os.environ.get("BATCH", 8))
UNITS1 = int(os.environ.get("UNITS1", 64))
UNITS2 = int(os.environ.get("UNITS2", 32))
EPOCHS = int(os.environ.get("EPOCHS", 40))
VAL_SPLIT = float(os.environ.get("VAL_SPLIT", 0.15))

# OneCycle LR config (start -> max -> end)
START_LR = float(os.environ.get("START_LR", 5e-5))
MAX_LR = float(os.environ.get("MAX_LR", 2e-4))
END_LR = float(os.environ.get("END_LR", 5e-5))

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)


# ---- Utilities ----
def find_dataset():
    for p in DATA_CANDIDATES:
        if p.exists():
            print("Using dataset:", p)
            return p
    raise FileNotFoundError("No suitable phase dataset found. Run earlier phases (phase4/5/6) first.")


def load_df(path):
    df = pd.read_parquet(path)
    return df


# Simple attention layer over time axis
class TemporalAttention(tf.keras.layers.Layer):
    def __init__(self, units=32, **kwargs):
        super().__init__(**kwargs)
        self.units = int(units)

    def build(self, input_shape):
        # input_shape = (batch, time, features)
        self.W = self.add_weight(shape=(input_shape[-1], self.units),
                                 initializer="glorot_uniform",
                                 trainable=True, name="att_W")
        self.v = self.add_weight(shape=(self.units, 1),
                                 initializer="glorot_uniform",
                                 trainable=True, name="att_v")
        super().build(input_shape)

    def call(self, inputs, mask=None):
        # u = tanh(inputs @ W) -> score = u @ v -> softmax over time
        # inputs: (batch, time, feat)
        u = tf.tanh(tf.tensordot(inputs, self.W, axes=1))            # (batch, time, units)
        score = tf.tensordot(u, self.v, axes=1)                       # (batch, time, 1)
        score = tf.squeeze(score, -1)                                 # (batch, time)
        attn = tf.nn.softmax(score, axis=-1)                          # (batch, time)
        attn = tf.expand_dims(attn, -1)                               # (batch,time,1)
        context = tf.reduce_sum(attn * inputs, axis=1)               # (batch, feat)
        return context

    def get_config(self):
        return {"units": self.units}


# OneCycleLR callback (batch-level)
class OneCycleLR(tf.keras.callbacks.Callback):
    def __init__(self, start_lr, max_lr, end_lr, total_steps):
        super().__init__()
        self.start_lr = float(start_lr)
        self.max_lr = float(max_lr)
        self.end_lr = float(end_lr)
        self.total_steps = int(total_steps)
        self.step = 0
        # up phase ratio (we'll go up for 30% then down)
        self.up_ratio = 0.3

    def on_train_begin(self, logs=None):
        tf.keras.backend.set_value(self.model.optimizer.lr, self.start_lr)

    def _calc_lr(self, step):
        if self.total_steps <= 1:
            return self.end_lr
        pct = step / float(self.total_steps)
        if pct <= self.up_ratio:
            # linear increase from start_lr to max_lr
            return self.start_lr + (self.max_lr - self.start_lr) * (pct / self.up_ratio)
        else:
            # linear decrease from max_lr to end_lr
            down_pct = (pct - self.up_ratio) / (1.0 - self.up_ratio)
            return self.max_lr + (self.end_lr - self.max_lr) * down_pct

    def on_train_batch_begin(self, batch, logs=None):
        lr = self._calc_lr(self.step)
        tf.keras.backend.set_value(self.model.optimizer.lr, lr)
        self.step += 1

    def on_train_end(self, logs=None):
        tf.keras.backend.set_value(self.model.optimizer.lr, self.end_lr)


# ---- Data preparation ----
def prepare_xy(df, seq_len=SEQ_LEN):
    # drop timestamp columns
    tscols = [c for c in df.columns if "timestamp" in c.lower() or "open_time" in c.lower() or c.lower() == "date"]
    df_num = df.drop(columns=tscols, errors="ignore").copy()

    tgt_pct = f"target_pct_{HORIZON}"
    tgt_dir = f"dir_{HORIZON}"
    if tgt_pct not in df_num.columns or tgt_dir not in df_num.columns:
        raise RuntimeError(f"Missing required columns: {tgt_pct} or {tgt_dir} in dataset.")

    feature_cols = [c for c in df_num.columns if c not in (tgt_pct, tgt_dir)]
    X_all = df_num[feature_cols].astype(np.float32).values
    Y_reg_all = df_num[[tgt_pct]].astype(np.float32).values.flatten()
    Y_dir_all = df_num[[tgt_dir]].astype(np.float32).values.flatten().astype(np.int32)

    # scaler
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X_all).astype(np.float32)

    # sequences
    X_seq, y_reg, y_dir = [], [], []
    n = len(Xs)
    for i in range(n - seq_len):
        X_seq.append(Xs[i:i + seq_len])
        y_reg.append(Y_reg_all[i + seq_len])
        y_dir.append(Y_dir_all[i + seq_len])

    X_seq = np.array(X_seq, dtype=np.float32)
    y_reg = np.array(y_reg, dtype=np.float32)
    y_dir = np.array(y_dir, dtype=np.int32)
    return X_seq, y_reg, y_dir, scaler, feature_cols


# ---- Model ----
def build_model(n_features, units1=UNITS1, units2=UNITS2, dropout=0.2, l2_reg=1e-4):
    inp = tf.keras.Input(shape=(None, n_features), name="input_seq")
    x = tf.keras.layers.GRU(units1, return_sequences=True, activation="tanh",
                            kernel_regularizer=tf.keras.regularizers.l2(l2_reg))(inp)
    x = tf.keras.layers.Dropout(dropout)(x)
    x = tf.keras.layers.GRU(units2, return_sequences=True, activation="tanh",
                            kernel_regularizer=tf.keras.regularizers.l2(l2_reg))(x)
    # attention (produces context vector)
    ctx = TemporalAttention(units=units2)(x)   # (batch, features)
    # small dense head
    h = tf.keras.layers.Dense(64, activation="relu")(ctx)
    h = tf.keras.layers.Dropout(0.18)(h)

    # outputs
    reg_out = tf.keras.layers.Dense(1, activation="linear", name="regression")(h)
    clf_out = tf.keras.layers.Dense(1, activation="sigmoid", name="classification")(h)

    model = tf.keras.Model(inputs=inp, outputs=[reg_out, clf_out])
    opt = tf.keras.optimizers.Adam(learning_rate=START_LR, clipnorm=1.0)
    model.compile(optimizer=opt,
                  loss={"regression": "mse", "classification": "binary_crossentropy"},
                  loss_weights={"regression": 1.0, "classification": 1.3},  # emphasise classification
                  metrics={"classification": "accuracy"})
    return model


# ---- Training runner ----
def run(seq_len=SEQ_LEN, batch=BATCH, epochs=EPOCHS):
    data_path = find_dataset()
    df = load_df(data_path)
    X, yreg, ydir, scaler, feature_cols = prepare_xy(df, seq_len=seq_len)
    if X is None or len(X) == 0:
        raise RuntimeError("Not enough data to form sequences. Reduce SEQ_LEN or provide more data.")

    n = len(X)
    split_idx = int((1 - VAL_SPLIT) * n)
    Xtr, Xv = X[:split_idx], X[split_idx:]
    ytr_reg, yv_reg = yreg[:split_idx], yreg[split_idx:]
    ytr_dir, yv_dir = ydir[:split_idx], ydir[split_idx:]

    # compute sample weights to balance classification classes in training set
    # higher weight for minority class
    counts = np.bincount(ytr_dir, minlength=2)
    # avoid division by zero
    counts = counts + 1e-6
    inv_freq = (counts.sum() / (counts * 2.0))  # normalized inverse frequency
    # map to per-sample weights
    sample_weights_clf = np.where(ytr_dir == 1, inv_freq[1], inv_freq[0]).astype(np.float32)

    print(f"\n📌 Data shapes -> Xtr: {Xtr.shape}, Xv: {Xv.shape}")
    print(f"Training class distribution (train): 0={counts[0]}, 1={counts[1]}")
    print(f"Using sample weight factor (class0, class1): {inv_freq[0]:.3f}, {inv_freq[1]:.3f}")

    # prepare tf.data with sample weights for classification output
    train_ds = tf.data.Dataset.from_tensor_slices(
        (Xtr, {"regression": ytr_reg, "classification": ytr_dir}, {"classification": sample_weights_clf})
    )
    train_ds = train_ds.shuffle(buffer_size=min(2000, len(Xtr)), seed=SEED).batch(batch).prefetch(tf.data.AUTOTUNE)

    val_ds = tf.data.Dataset.from_tensor_slices(
        (Xv, {"regression": yv_reg, "classification": yv_dir})
    ).batch(batch).prefetch(tf.data.AUTOTUNE)

    # build model
    model = build_model(X.shape[2], units1=UNITS1, units2=UNITS2)

    # callbacks
    ckpt = OUT_DIR / "best_model.h5"
    steps_per_epoch = max(1, math.ceil(len(Xtr) / batch))
    total_steps = steps_per_epoch * epochs
    onecycle = OneCycleLR(START_LR, MAX_LR, END_LR, total_steps)

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(str(ckpt), monitor="val_loss", save_best_only=True, verbose=1),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1),
        onecycle
    ]

    print("\n⚙️ Starting training ...")
    hist = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks, verbose=1)

    # save artifacts
    joblib.dump({"scaler": scaler, "feature_cols": feature_cols, "seq_len": seq_len}, OUT_DIR / "scaler_and_cols.pkl")
    pd.DataFrame(hist.history).to_csv(OUT_DIR / "training_history.csv", index=False)

    # evaluate using best model
    best = tf.keras.models.load_model(str(ckpt), custom_objects={"TemporalAttention": TemporalAttention})
    preds = best.predict(Xv, verbose=0)
    pred_reg = preds[0].flatten()
    pred_clf = preds[1].flatten()
    rmse = mean_squared_error(yv_reg, pred_reg, squared=False)
    dir_acc = accuracy_score(yv_dir, (pred_clf >= 0.5).astype(int))

    report_lines = [
        "Stage-1 Plus (BNB 1h) training report",
        f"Config: SEQ_LEN={seq_len}, BATCH={batch}, UNITS={UNITS1}/{UNITS2}, EPOCHS={epochs}",
        f"Samples: total={n}, train={len(Xtr)}, val={len(Xv)}",
        f"1h RMSE_pct = {rmse:.6f}",
        f"1h DIR_ACC = {dir_acc:.4f}",
        f"Best model: {ckpt}"
    ]
    (OUT_DIR / "training_report.txt").write_text("\n".join(report_lines))
    print("\n✅ Training finished. Report:")
    print("\n".join(report_lines))


if __name__ == "__main__":
    try:
        run(seq_len=SEQ_LEN, batch=BATCH, epochs=EPOCHS)
    except tf.errors.ResourceExhaustedError:
        print("⚠️ OOM during training. Try reducing SEQ_LEN (e.g. 64 -> 48), BATCH (8->4) or UNITS.")
    except Exception:
        traceback.print_exc()
        raise
