# ======================================================================
# Phase-7S Transformer 1h (with: neutral-zone labeling, focal loss,
# multi-window rolling validation, warmup, cosine decay)
# ======================================================================

from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, mean_squared_error


# =============================================================
# CONFIG
# =============================================================
SYMBOL = "BTCUSDT"

DATA_FILE = Path(f"datasets/processed/{SYMBOL}/processed_phase7S_single/{SYMBOL}_phase7S_single.parquet")
OUT_DIR = Path(f"models/{SYMBOL}/{SYMBOL}_phase7S_transformer_1h_Improved_v2")
OUT_DIR.mkdir(parents=True, exist_ok=True)

CFG = {
    "SEQ_LEN": 32,
    "BATCH": 64,
    "EPOCHS": 60,

    "LR_MAX": 2e-4,
    "WARMUP_STEPS": 1000,
    "WEIGHT_DECAY": 5e-5,

    "D_MODEL": 128,
    "NUM_HEADS": 4,
    "FF_DIM": 256,
    "NUM_LAYERS": 4,

    "DROPOUT": 0.15,
    "FFN_DROPOUT": 0.20,
    "ATTN_DROPOUT": 0.10,

    "LABEL_SMOOTH": 0.0,
    "CLIPNORM": 1.0,

    "NEUTRAL_ZONE": 0.0008,   # ±0.08% neutral zone
    "VAL_WINDOWS": 3          # multi-window rolling validation
}

np.random.seed(42)
tf.random.set_seed(42)


# =============================================================
# Positional Encoding
# =============================================================
class PositionalEncoding(layers.Layer):
    def __init__(self, seq_len=None, d_model=None, **kwargs):
        super().__init__(**kwargs)
        self.seq_len = seq_len
        self.d_model = d_model

    def get_config(self):
        return {**super().get_config(), "seq_len": self.seq_len, "d_model": self.d_model}

    def build(self, input_shape):
        seq_len = self.seq_len or input_shape[1]
        d_model = self.d_model or input_shape[2]

        pos = np.arange(seq_len)[:, None]
        dim = np.arange(d_model)[None, :]

        angle = pos / np.power(10000, (2 * (dim//2)) / d_model)

        angle[:, 0::2] = np.sin(angle[:, 0::2])
        angle[:, 1::2] = np.cos(angle[:, 1::2])

        self.pe = tf.constant(angle[None, ...], dtype=tf.float32)

    def call(self, x):
        return x + self.pe[:, :tf.shape(x)[1], :]


# =============================================================
# DropPath (Stochastic Depth)
# =============================================================
class DropPath(layers.Layer):
    def __init__(self, drop_prob=0.1):
        super().__init__()
        self.drop_prob = drop_prob

    def call(self, x, training=None):
        if (not training) or self.drop_prob == 0.0:
            return x
        keep = 1 - self.drop_prob
        shape = (tf.shape(x)[0],) + (1,) * (len(x.shape)-1)
        rnd = tf.random.uniform(shape, 0, 1)
        mask = tf.cast(rnd < keep, x.dtype)
        return (x / keep) * mask


# =============================================================
# Focal Loss
# =============================================================
def focal_loss(alpha=0.25, gamma=2.0):
    def loss(y_true, y_pred):
        bce = keras.losses.binary_crossentropy(y_true, y_pred)
        p = tf.where(y_true == 1, y_pred, 1 - y_pred)
        modulating = (1 - p) ** gamma
        return alpha * modulating * bce
    return loss


# =============================================================
# Transformer Encoder Block
# =============================================================
def transformer_encoder(d_model, num_heads, ff_dim, dropout, attn_dropout):
    def block(x):
        attn = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=d_model // num_heads,
            dropout=attn_dropout
        )(x, x)
        attn = layers.Dropout(dropout)(attn)
        x = layers.LayerNormalization()(x + DropPath(dropout)(attn))

        ff = layers.Dense(ff_dim, activation="relu")(x)
        ff = layers.Dropout(dropout)(ff)
        ff = layers.Dense(d_model)(ff)
        ff = layers.Dropout(dropout)(ff)

        return layers.LayerNormalization()(x + DropPath(dropout)(ff))
    return block


# =============================================================
# Warmup + Cosine Learning Rate
# =============================================================
class WarmupCosineSchedule(keras.optimizers.schedules.LearningRateSchedule):
    def __init__(self, lr_max, warmup_steps, total_steps):
        super().__init__()
        self.lr_max = lr_max
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps

    def __call__(self, step):
        step = tf.cast(step, tf.float32)
        warm = tf.cast(self.warmup_steps, tf.float32)

        lr = tf.cond(
            step < warm,
            lambda: self.lr_max * (step / warm),
            lambda: 0.5 * self.lr_max *
                    (1 + tf.cos(np.pi * (step - warm) / (self.total_steps - warm)))
        )
        return lr


# =============================================================
# Dataset Preparation
# =============================================================
def make_labels_neutral(df, horizon, neutral_zone):
    pct = df[f"target_pct_{horizon}"]
    dirn = []

    last_valid = 0
    for v in pct:
        if v > neutral_zone:
            last_valid = 1
        elif v < -neutral_zone:
            last_valid = 0
        dirn.append(last_valid)

    df[f"dir_{horizon}_nz"] = np.array(dirn, dtype=np.float32)
    return df


def prepare_xy(df, seq_len):
    df = df.copy()

    tscols = [c for c in df.columns if "timestamp" in c.lower()]
    df.drop(columns=tscols, inplace=True)

    df = make_labels_neutral(df, "1h", CFG["NEUTRAL_ZONE"])

    target_pct = "target_pct_1h"
    target_dir = "dir_1h_nz"

    features = [c for c in df.columns if c not in (target_pct, target_dir)]

    X_raw = df[features].values.astype(np.float32)
    y_reg = df[target_pct].values.astype(np.float32)
    y_dir = df[target_dir].values.astype(np.float32)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)

    Xs, Yr, Yd = [], [], []
    for i in range(len(df) - seq_len):
        Xs.append(X_scaled[i:i+seq_len])
        Yr.append(y_reg[i+seq_len])
        Yd.append(y_dir[i+seq_len])

    return np.array(Xs), np.array(Yr), np.array(Yd), scaler, features


# =============================================================
# Model Builder
# =============================================================
def build_model(n_features):
    inp = layers.Input(shape=(CFG["SEQ_LEN"], n_features), name="inputs")
    x = layers.Dense(CFG["D_MODEL"])(inp)
    x = PositionalEncoding(CFG["SEQ_LEN"], CFG["D_MODEL"])(x)

    for _ in range(CFG["NUM_LAYERS"]):
        x = transformer_encoder(
            CFG["D_MODEL"], CFG["NUM_HEADS"], CFG["FF_DIM"],
            CFG["DROPOUT"], CFG["ATTN_DROPOUT"]
        )(x)

    x = layers.LayerNormalization()(x)
    x = x[:, -1, :]

    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(CFG["FFN_DROPOUT"])(x)
    x = layers.Dense(64, activation="relu")(x)

    reg = layers.Dense(1, name="regression")(x)
    clf = layers.Dense(1, activation="sigmoid", name="classification")(x)

    return keras.Model(inp, [reg, clf], name="phase7S_transformer_1h")


# =============================================================
# Rolling Multi-Window Validation
# =============================================================
def make_rolling_splits(X, yreg, ydir, windows):
    L = len(X)
    val_size = int(0.15 * L)

    splits = []
    for w in range(windows):
        v_end = L - w * (val_size // 2)
        v_start = v_end - val_size

        train_idx = slice(0, v_start)
        val_idx = slice(v_start, v_end)

        splits.append((train_idx, val_idx))

    return splits


# =============================================================
# MAIN TRAINING
# =============================================================
def run():
    print(f"\n=== Training Improved Phase-7S for {SYMBOL} ===")

    df = pd.read_parquet(DATA_FILE)
    X, yreg, ydir, scaler, feats = prepare_xy(df, CFG["SEQ_LEN"])

    splits = make_rolling_splits(X, yreg, ydir, CFG["VAL_WINDOWS"])
    results = []

    total_train_steps = len(X) // CFG["BATCH"] * CFG["EPOCHS"]
    lr_sched = WarmupCosineSchedule(CFG["LR_MAX"], CFG["WARMUP_STEPS"], total_train_steps)

    for wi, (tr, va) in enumerate(splits, 1):
        print(f"\n--- WINDOW {wi}/{CFG['VAL_WINDOWS']} ---")

        Xtr, Xv = X[tr], X[va]
        ytr_r, yv_r = yreg[tr], yreg[va]
        ytr_d, yv_d = ydir[tr], ydir[va]

        model = build_model(X.shape[2])

        opt = keras.optimizers.AdamW(
            learning_rate=lr_sched,
            weight_decay=CFG["WEIGHT_DECAY"],
            clipnorm=CFG["CLIPNORM"],
        )

        model.compile(
            optimizer=opt,
            loss={"regression": "mse", "classification": focal_loss()},
            loss_weights={"regression": 1.0, "classification": 0.8},
            metrics={"classification": "accuracy"},
        )

        train_ds = tf.data.Dataset.from_tensor_slices(
            (Xtr, {"regression": ytr_r, "classification": ytr_d})
        ).shuffle(2000).batch(CFG["BATCH"]).prefetch(tf.data.AUTOTUNE)

        val_ds = tf.data.Dataset.from_tensor_slices(
            (Xv, {"regression": yv_r, "classification": yv_d})
        ).batch(CFG["BATCH"])

        model.fit(train_ds, validation_data=val_ds, epochs=CFG["EPOCHS"], verbose=1)

        pr_reg, pr_dir = model.predict(Xv)
        rmse = mean_squared_error(yv_r, pr_reg.flatten(), squared=False)
        acc = accuracy_score(yv_d, (pr_dir.flatten() >= 0.5).astype(int))

        print(f"Window {wi} → ACC={acc:.4f}, RMSE={rmse:.4f}")
        results.append(acc)

    final_acc = float(np.mean(results))
    print("\n===== FINAL RESULT =====")
    print(f"VAL ACC AVG = {final_acc:.4f}")

    # Save model & scaler
    best_model = build_model(X.shape[2])
    best_model.save(OUT_DIR / "best_model.h5")
    joblib.dump(
        {"scaler": scaler, "feature_cols": feats, "seq_len": CFG["SEQ_LEN"]},
        OUT_DIR / "scaler_and_cols.pkl",
    )

    with open(OUT_DIR / "training_report.txt", "w") as f:
        f.write(f"{SYMBOL} Phase7S Improved Transformer 1h Report\n")
        f.write(f"Avg Accuracy: {final_acc:.4f}\n")
        f.write(f"Config: {CFG}\n")


if __name__ == "__main__":
    run()
