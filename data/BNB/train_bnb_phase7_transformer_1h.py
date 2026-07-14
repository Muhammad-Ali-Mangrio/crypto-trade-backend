# ====================================================================
# Phase-7S Transformer 1h — CLEAN VERSION (BEST MODEL ONLY)
# Fix: timestamp/date columns removed, dtype issues fixed, get_config() for LR
# Resolves WarmupCosine loading issue via custom_object_scope
# Saves: best_model.h5, training_history.csv, training_report.txt
# ====================================================================

from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import os, math, time
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, mean_squared_error, confusion_matrix

from tensorflow.keras.utils import custom_object_scope

# Try to import KerasCV FocalLoss; fallback to BCE
try:
    from keras_cv.losses import FocalLoss
    _HAS_KERAS_CV = True
except Exception:
    _HAS_KERAS_CV = False

# ============================================================
# CONFIG
# ============================================================
SYMBOL = "BNBUSDT"
DATA_FILE = Path(f"datasets/processed/{SYMBOL}/processed_phase7S_single/{SYMBOL}_phase7S_single.parquet")
OUT_DIR = Path(f"models/{SYMBOL}/{SYMBOL}_phase7S_transformer_1h_Final")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Memmap paths
X_MEMMAP = OUT_DIR / "tmp_Xs.dat"
YR_MEMMAP = OUT_DIR / "tmp_Yr.dat"
YD_MEMMAP = OUT_DIR / "tmp_Yd.dat"

CFG = {
    "SEQ_LEN": 24,
    "BATCH": 8,
    "EPOCHS": 60,
    "BASE_LR": 1.2e-4,
    "WEIGHT_DECAY": 6e-5,
    "D_MODEL": 64,
    "NUM_HEADS": 2,
    "FF_DIM": 128,
    "NUM_LAYERS": 2,
    "DROPOUT": 0.18,
    "ATTN_DROPOUT": 0.08,
    "FFN_DROPOUT": 0.22,
    "LABEL_SMOOTH": 0.0,
    "PATIENCE": 10,
    "CLIPNORM": 1.0,
    "MIN_MOVE": 0.00025,
    "FOCAL_ALPHA": 0.25,
    "FOCAL_GAMMA": 2.0,
    "WARMUP_EPOCHS": 3,
}

HORIZON = "1h"

np.random.seed(42)
tf.random.set_seed(42)


# ============================================================
# Positional Encoding (Serializable)
# ============================================================
@tf.keras.utils.register_keras_serializable(package="custom_layers")
class PositionalEncoding(layers.Layer):
    def __init__(self, seq_len=None, d_model=None, **kwargs):
        super().__init__(**kwargs)
        self.seq_len = seq_len
        self.d_model = d_model
        self.pos_encoding = None

    def build(self, input_shape):
        seq_len = int(self.seq_len or input_shape[1])
        d_model = int(self.d_model or input_shape[2])

        pos = np.arange(seq_len)[:, np.newaxis]
        dims = np.arange(d_model)[np.newaxis, :]
        angles = 1 / np.power(10000, (2 * (dims // 2)) / float(d_model))

        angle_rads = pos * angles
        angle_rads[:, 0::2] = np.sin(angle_rads[:, 0::2])
        angle_rads[:, 1::2] = np.cos(angle_rads[:, 1::2])

        self.pos_encoding = tf.constant(angle_rads[np.newaxis, ...], dtype=tf.float32)

    def call(self, x):
        pe = self.pos_encoding
        L = tf.shape(x)[1]
        return x + pe[:, :L, :]

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"seq_len": self.seq_len, "d_model": self.d_model})
        return cfg


# ============================================================
# Transformer Encoder Block
# ============================================================
def transformer_encoder(d_model, num_heads, ff_dim, dropout, attn_dropout, l2):
    key_dim = max(1, d_model // num_heads)

    def block(x):
        attn = layers.MultiHeadAttention(num_heads=num_heads, key_dim=key_dim, dropout=attn_dropout)(x, x)
        attn = layers.Dropout(dropout)(attn)
        out1 = layers.LayerNormalization()(x + attn)

        ff = layers.Dense(ff_dim, activation="relu", kernel_regularizer=regularizers.l2(l2))(out1)
        ff = layers.Dropout(dropout)(ff)
        ff = layers.Dense(d_model, kernel_regularizer=regularizers.l2(l2))(ff)
        ff = layers.Dropout(dropout)(ff)

        return layers.LayerNormalization()(out1 + ff)

    return block


# ============================================================
# Warmup + Cosine LR
# ============================================================
class WarmupCosine(tf.keras.optimizers.schedules.LearningRateSchedule):
    def __init__(self, base_lr, total_steps, warmup_steps=1000, min_lr=1e-7):
        super().__init__()
        self.base_lr = base_lr
        self.total_steps = total_steps
        self.warmup_steps = warmup_steps
        self.min_lr = min_lr

    def __call__(self, step):
        step = tf.cast(step, tf.float32)
        warmup_steps_f = tf.cast(self.warmup_steps, tf.float32)
        total_steps_f = tf.cast(self.total_steps, tf.float32)

        warmup_lr = self.base_lr * (step / tf.maximum(warmup_steps_f, 1.0))
        cosine_steps = tf.maximum(step - warmup_steps_f, 0.0)
        cosine_total = tf.maximum(total_steps_f - warmup_steps_f, 1.0)
        cosine_decay = 0.5 * (1 + tf.cos(np.pi * cosine_steps / cosine_total))
        decayed = (self.base_lr - self.min_lr) * cosine_decay + self.min_lr

        return tf.where(step < warmup_steps_f, warmup_lr, decayed)

    def get_config(self):
        return {
            "base_lr": self.base_lr,
            "total_steps": self.total_steps,
            "warmup_steps": self.warmup_steps,
            "min_lr": self.min_lr
        }


# ============================================================
# Memmap Builder
# ============================================================
def prepare_memmap_full(df, seq_len):
    tgt_pct = f"target_pct_{HORIZON}"
    tgt_dir = f"dir_{HORIZON}"

    df = df.dropna().reset_index(drop=True)
    tscols = [c for c in df.columns if "timestamp" in c.lower() or "date" in c.lower()]
    df = df.drop(columns=tscols, errors="ignore")
    df = df[df[tgt_pct].abs() >= CFG["MIN_MOVE"]].reset_index(drop=True)

    feature_cols = [c for c in df.columns if c not in (tgt_pct, tgt_dir)]
    X_all = df[feature_cols].astype(np.float32).values
    y_reg = df[tgt_pct].astype(np.float32).values
    y_dir = df[tgt_dir].astype(np.int8).values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_all)

    N = len(X_scaled) - seq_len
    D = X_scaled.shape[1]

    if not X_MEMMAP.exists():
        Xs = np.memmap(str(X_MEMMAP), dtype="float32", mode="w+", shape=(N, seq_len, D))
        for i in range(N):
            Xs[i] = X_scaled[i:i+seq_len]
        del Xs

    if not YR_MEMMAP.exists():
        Yr = np.memmap(str(YR_MEMMAP), dtype="float32", mode="w+", shape=(N,))
        for i in range(N):
            Yr[i] = y_reg[i+seq_len]
        del Yr

    if not YD_MEMMAP.exists():
        Yd = np.memmap(str(YD_MEMMAP), dtype="uint8", mode="w+", shape=(N,))
        for i in range(N):
            Yd[i] = y_dir[i+seq_len]
        del Yd

    joblib.dump({"scaler": scaler, "feature_cols": feature_cols, "seq_len": seq_len}, OUT_DIR / "scaler_and_cols.pkl")
    return int(N), int(D), feature_cols


# ============================================================
# Build Model
# ============================================================
def build_model(n_features, seq_len):
    inp = layers.Input(shape=(seq_len, n_features))
    x = layers.TimeDistributed(layers.Dense(CFG["D_MODEL"]))(inp)
    x = PositionalEncoding(seq_len=seq_len, d_model=CFG["D_MODEL"])(x)
    for _ in range(CFG["NUM_LAYERS"]):
        x = transformer_encoder(
            CFG["D_MODEL"], CFG["NUM_HEADS"], CFG["FF_DIM"],
            CFG["DROPOUT"], CFG["ATTN_DROPOUT"], CFG["WEIGHT_DECAY"]
        )(x)
    x = layers.LayerNormalization()(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(384, activation="relu")(x)
    x = layers.Dropout(CFG["FFN_DROPOUT"])(x)
    x = layers.Dense(192, activation="relu")(x)
    x = layers.Dropout(CFG["FFN_DROPOUT"])(x)
    reg = layers.Dense(1, name="regression")(x)
    clf = layers.Dense(1, activation="sigmoid", name="classification")(x)
    return keras.Model(inputs=inp, outputs=[reg, clf])


# ============================================================
# Generator
# ============================================================
def gen_from_memmap(x_path, y_r_path, y_d_path, start, stop, seq_len, D, N_all):
    Xs = np.memmap(str(x_path), dtype="float32", mode="r", shape=(N_all, seq_len, D))
    Yr = np.memmap(str(y_r_path), dtype="float32", mode="r", shape=(N_all,))
    Yd = np.memmap(str(y_d_path), dtype="uint8", mode="r", shape=(N_all,))
    for i in range(start, stop):
        yield Xs[i], {"regression": Yr[i], "classification": Yd[i]}


# ============================================================
# TRAINING
# ============================================================
def run():
    df = pd.read_parquet(DATA_FILE)
    seq_len = CFG["SEQ_LEN"]
    N_all, D, feature_cols = prepare_memmap_full(df, seq_len)
    split = int(0.85 * N_all)
    N_train, N_val = split, N_all - split

    model = build_model(D, seq_len)
    steps = math.ceil(N_train / CFG["BATCH"])
    total_steps = CFG["EPOCHS"] * steps
    warmup_steps = CFG["WARMUP_EPOCHS"] * steps
    lr_schedule = WarmupCosine(CFG["BASE_LR"], total_steps, warmup_steps)

    optimizer = keras.optimizers.AdamW(
        learning_rate=lr_schedule,
        weight_decay=CFG["WEIGHT_DECAY"],
        clipnorm=CFG["CLIPNORM"]
    )

    clf_loss = FocalLoss(alpha=CFG["FOCAL_ALPHA"], gamma=CFG["FOCAL_GAMMA"]) if _HAS_KERAS_CV \
        else keras.losses.BinaryCrossentropy(label_smoothing=CFG["LABEL_SMOOTH"])

    model.compile(
        optimizer=optimizer,
        loss={"regression": "mse", "classification": clf_loss},
        loss_weights={"regression": 0.15, "classification": 1.0},
        metrics={"classification": "accuracy"}
    )

    # Save only best .h5 model
    ckpt_h5 = OUT_DIR / "best_model.h5"
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            filepath=str(ckpt_h5),
            save_best_only=True,
            save_weights_only=False,
            monitor="val_classification_accuracy",
            mode="max"
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_classification_accuracy",
            patience=CFG["PATIENCE"],
            restore_best_weights=True,
            mode="max"
        )
    ]

    output_signature = (
        tf.TensorSpec(shape=(seq_len, D), dtype=tf.float32),
        {
            "regression": tf.TensorSpec(shape=(), dtype=tf.float32),
            "classification": tf.TensorSpec(shape=(), dtype=tf.float32),
        }
    )

    train_ds = tf.data.Dataset.from_generator(
        lambda: gen_from_memmap(X_MEMMAP, YR_MEMMAP, YD_MEMMAP, 0, split, seq_len, D, N_all),
        output_signature=output_signature
    ).shuffle(4096).batch(CFG["BATCH"], drop_remainder=True).prefetch(tf.data.AUTOTUNE)

    val_ds = tf.data.Dataset.from_generator(
        lambda: gen_from_memmap(X_MEMMAP, YR_MEMMAP, YD_MEMMAP, split, N_all, seq_len, D, N_all),
        output_signature=output_signature
    ).batch(CFG["BATCH"], drop_remainder=False).prefetch(tf.data.AUTOTUNE)

    # Train
    t0 = time.time()
    history = model.fit(train_ds, validation_data=val_ds, epochs=CFG["EPOCHS"], callbacks=callbacks)
    elapsed = time.time() - t0
    pd.DataFrame(history.history).to_csv(OUT_DIR / "training_history.csv", index=False)

    # Load BEST model with custom_object_scope
    with custom_object_scope({"WarmupCosine": WarmupCosine, "PositionalEncoding": PositionalEncoding}):
        best_model = keras.models.load_model(str(ckpt_h5))

    Xs_val = np.memmap(str(X_MEMMAP), dtype="float32", mode="r", shape=(N_all, seq_len, D))[split:]
    Yr_val = np.memmap(str(YR_MEMMAP), dtype="float32", mode="r", shape=(N_all,))[split:]
    Yd_val = np.memmap(str(YD_MEMMAP), dtype="uint8", mode="r", shape=(N_all,))[split:]

    pred_r, pred_d = best_model.predict(Xs_val, batch_size=CFG["BATCH"])
    rmse = mean_squared_error(Yr_val, pred_r.flatten(), squared=False)
    acc = accuracy_score(Yd_val, (pred_d.flatten() >= 0.5).astype(int))
    cm = confusion_matrix(Yd_val, (pred_d.flatten() >= 0.5).astype(int)).tolist()

    report = OUT_DIR / "training_report.txt"
    with open(report, "w") as f:
        f.write("===== Transformer Training Report =====\n")
        f.write(f"RMSE: {rmse:.6f}\n")
        f.write(f"Accuracy: {acc:.4f}\n")
        f.write(f"Confusion Matrix: {cm}\n")
        f.write(f"Best Model (.h5): {ckpt_h5}\n")
        f.write(f"Training Time: {elapsed:.2f} sec\n")

    print("Training DONE ✔")
    print("Saved:")
    print(" →", ckpt_h5)
    print("Report:", report)


if __name__ == "__main__":
    run()
