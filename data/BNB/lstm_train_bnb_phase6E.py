"""
BNBUSDT Phase-6E Multi-Target LSTM (Upgraded)
-----------------------------------------------------------
- Separate classification heads for 6h/12h/24h (reduces interference)
- Larger LSTM capacity + Attention to capture short-horizon patterns
- BatchNormalization, better dropout/L2, lower LR
- Improved callbacks and reporting
- Sample-weight based class balancing for classification heads

Drop-in replacement for your original training script. Adjust paths/params as needed.
"""

import os
from pathlib import Path
import traceback
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks, regularizers
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, accuracy_score

# -----------------------------
# CONFIG
# -----------------------------
SYMBOL = "BNBUSDT"
DATA_PATH = Path(f"datasets/processed/{SYMBOL}/processed_phase6E_multi/{SYMBOL}_phase6E_multi_targets.parquet")
SAVE_DIR = Path(f"models/{SYMBOL}/{SYMBOL}_phase6E")
SAVE_DIR.mkdir(parents=True, exist_ok=True)

# TRAINING HYPERPARAMS (tweakable)
EPOCHS = 150
BATCH_SIZE = 64
LR = 3e-4
EARLYSTOP_PATIENCE = 40
REDUCELR_PATIENCE = 12
SEED = 42

np.random.seed(SEED)
tf.random.set_seed(SEED)

# -----------------------------
# LOAD DATA
# -----------------------------
print(f"📦 Loading {DATA_PATH}")
if not DATA_PATH.exists():
    raise FileNotFoundError(f"Data file not found: {DATA_PATH}")

df = pd.read_parquet(DATA_PATH)

if "split" not in df.columns:
    print("⚠️ 'split' column missing — performing random 85/15 split...")
    df["split"] = "train"
    val_idx = df.sample(frac=0.15, random_state=SEED).index
    df.loc[val_idx, "split"] = "val"

train_df = df[df["split"] == "train"].copy()
val_df = df[df["split"] == "val"].copy()

# target columns (kept explicit)
reg_cols = ["future_return_6h", "future_return_12h", "future_return_24h"]
cls_cols = ["direction_6h", "direction_12h", "direction_24h"]
all_targets = reg_cols + cls_cols
missing = [c for c in all_targets if c not in df.columns]
if missing:
    raise KeyError(f"❌ Missing target columns: {missing}")

# FEATURES
drop_cols = [
    "15m_timestamp", "1m_timestamp", "1h_timestamp",
    "4h_timestamp", "1d_timestamp",
    *all_targets, "split"
]
feature_cols = [c for c in df.columns if c not in drop_cols]
# keep numeric features only
df_num = df[feature_cols].select_dtypes(include=[np.number])
feature_cols = df_num.columns.tolist()
print(f"✅ Using {len(feature_cols)} numeric features.")

# SCALE
scaler = StandardScaler()
X_train = scaler.fit_transform(train_df[feature_cols])
X_val = scaler.transform(val_df[feature_cols])
joblib.dump({"scaler": scaler, "feature_cols": feature_cols}, SAVE_DIR / "scaler_and_cols.pkl")
print("💾 Saved scaler_and_cols.pkl")

# TARGETS as separate arrays / dicts for Keras
y_train_reg = train_df[reg_cols].values
y_val_reg = val_df[reg_cols].values

y_train_cls = train_df[cls_cols].values.astype(int)
y_val_cls = val_df[cls_cols].values.astype(int)

# create dict targets for fit()
y_train_dict = {
    "reg_6h": y_train_reg[:, 0],
    "reg_12h": y_train_reg[:, 1],
    "reg_24h": y_train_reg[:, 2],
    "cls_6h": y_train_cls[:, 0],
    "cls_12h": y_train_cls[:, 1],
    "cls_24h": y_train_cls[:, 2],
}

y_val_dict = {
    "reg_6h": y_val_reg[:, 0],
    "reg_12h": y_val_reg[:, 1],
    "reg_24h": y_val_reg[:, 2],
    "cls_6h": y_val_cls[:, 0],
    "cls_12h": y_val_cls[:, 1],
    "cls_24h": y_val_cls[:, 2],
}

# -----------------------------
# SAMPLE WEIGHTS FOR CLASS IMBALANCE (per-output)
# -----------------------------
# compute simple positive class up-weighting arrays
def make_sample_weight(y, pos_weight=1.15):
    # y is 1D array of 0/1
    w = np.ones_like(y, dtype=float)
    pos_idx = (y == 1)
    neg_idx = (y == 0)
    # scale positives slightly
    w[pos_idx] = pos_weight
    w[neg_idx] = 1.0
    return w

sample_weight_train = {
    "reg_6h": None,
    "reg_12h": None,
    "reg_24h": None,
    "cls_6h": make_sample_weight(y_train_cls[:, 0], pos_weight=1.15),
    "cls_12h": make_sample_weight(y_train_cls[:, 1], pos_weight=1.10),
    "cls_24h": make_sample_weight(y_train_cls[:, 2], pos_weight=1.05),
}

sample_weight_val = {
    "reg_6h": None,
    "reg_12h": None,
    "reg_24h": None,
    "cls_6h": np.ones_like(y_val_cls[:, 0], dtype=float),
    "cls_12h": np.ones_like(y_val_cls[:, 1], dtype=float),
    "cls_24h": np.ones_like(y_val_cls[:, 2], dtype=float),
}

# -----------------------------
# MODEL
# -----------------------------
INPUT_DIM = X_train.shape[1]

def build_model(input_dim):
    X_in = keras.Input(shape=(1, input_dim), name="X")

    # conv to project features into channel dimension
    x = layers.Conv1D(128, 1, activation="relu")(X_in)
    x = layers.LayerNormalization()(x)
    x = layers.SpatialDropout1D(0.20)(x)

    # stacked BiLSTMs with larger capacity
    x = layers.Bidirectional(
        layers.LSTM(256, return_sequences=True, dropout=0.20, recurrent_dropout=0.10)
    )(x)

    x = layers.Bidirectional(
        layers.LSTM(192, return_sequences=True, dropout=0.15, recurrent_dropout=0.08)
    )(x)

    # Attention block: self-attention-like using the Keras Attention layer
    attn = layers.Attention(name="self_attention")([x, x])
    # flatten attention output (global pooling pattern)
    attn_pool = layers.GlobalAveragePooling1D()(attn)

    # also pool LSTM outputs
    lstm_pool = layers.GlobalAveragePooling1D()(x)

    # combined representation
    comb = layers.Concatenate()([lstm_pool, attn_pool])
    comb = layers.Dense(256, activation="relu", kernel_regularizer=regularizers.l2(1e-5))(comb)
    comb = layers.BatchNormalization()(comb)
    comb = layers.Dropout(0.35)(comb)

    comb = layers.Dense(128, activation="relu", kernel_regularizer=regularizers.l2(1e-5))(comb)
    comb = layers.BatchNormalization()(comb)
    comb = layers.Dropout(0.30)(comb)

    # REGRESSION HEADS (separate outputs) - scalar per horizon
    reg_6 = layers.Dense(1, name="reg_6h")(comb)
    reg_12 = layers.Dense(1, name="reg_12h")(comb)
    reg_24 = layers.Dense(1, name="reg_24h")(comb)

    # CLASSIFICATION HEADS (separate outputs)
    cls_6 = layers.Dense(64, activation="relu")(comb)
    cls_6 = layers.BatchNormalization()(cls_6)
    cls_6 = layers.Dropout(0.25)(cls_6)
    cls_6 = layers.Dense(1, activation="sigmoid", name="cls_6h")(cls_6)

    cls_12 = layers.Dense(64, activation="relu")(comb)
    cls_12 = layers.BatchNormalization()(cls_12)
    cls_12 = layers.Dropout(0.25)(cls_12)
    cls_12 = layers.Dense(1, activation="sigmoid", name="cls_12h")(cls_12)

    cls_24 = layers.Dense(64, activation="relu")(comb)
    cls_24 = layers.BatchNormalization()(cls_24)
    cls_24 = layers.Dropout(0.20)(cls_24)
    cls_24 = layers.Dense(1, activation="sigmoid", name="cls_24h")(cls_24)

    model = keras.Model(inputs=X_in, outputs=[reg_6, reg_12, reg_24, cls_6, cls_12, cls_24])

    losses = {
        "reg_6h": "mse",
        "reg_12h": "mse",
        "reg_24h": "mse",
        "cls_6h": keras.losses.BinaryCrossentropy(label_smoothing=0.03),
        "cls_12h": keras.losses.BinaryCrossentropy(label_smoothing=0.03),
        "cls_24h": keras.losses.BinaryCrossentropy(label_smoothing=0.02),
    }

    metrics = {
        "cls_6h": "accuracy",
        "cls_12h": "accuracy",
        "cls_24h": "accuracy",
    }

    opt = keras.optimizers.Adam(learning_rate=LR)

    model.compile(optimizer=opt, loss=losses, metrics=metrics)
    return model

model = build_model(INPUT_DIM)
model.summary()

# -----------------------------
# CALLBACKS
# -----------------------------
ckpt_path = str(SAVE_DIR / "best_model.h5")
best_epoch_file = SAVE_DIR / "best_epoch.txt"

class TrackBestEpoch(callbacks.Callback):
    def on_train_begin(self, logs=None):
        self.best = np.inf
        self.best_epoch = 0

    def on_epoch_end(self, epoch, logs=None):
        val_loss = logs.get("val_loss") if logs is not None else None
        if val_loss is not None and val_loss < self.best:
            self.best = val_loss
            self.best_epoch = epoch + 1
            with open(best_epoch_file, "w") as f:
                f.write(str(self.best_epoch))

early_stop = callbacks.EarlyStopping(monitor="val_loss", patience=EARLYSTOP_PATIENCE, restore_best_weights=True, verbose=1)
reduce_lr = callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=REDUCELR_PATIENCE, verbose=1, min_lr=1e-6)
model_ckpt = callbacks.ModelCheckpoint(ckpt_path, monitor="val_loss", save_best_only=True, verbose=1)
track_epoch = TrackBestEpoch()

# tensorboard optional
tb_logdir = SAVE_DIR / "tb_logs"
tensorboard_cb = callbacks.TensorBoard(log_dir=str(tb_logdir))

# -----------------------------
# PREPARE INPUTS FOR fit()
# -----------------------------
# Keras expects inputs shaped (batch, timesteps, features), we use timesteps=1
X_train_in = X_train.reshape((-1, 1, INPUT_DIM))
X_val_in = X_val.reshape((-1, 1, INPUT_DIM))

# Keras multi-output sample_weight expects a list matching y list or a dict
# we will pass sample_weight as a dict where regression weights are None (ignored)

# Build sample_weight mapping that matches model outputs order
# model.output_names gives the output ordering
print("Model outputs:", model.output_names)

# Build callbacks list
cbs = [early_stop, reduce_lr, model_ckpt, track_epoch, tensorboard_cb]

# -----------------------------
# TRAIN
# -----------------------------
print('\n🚀 Starting training ...\n')

history = model.fit(
    X_train_in,
    [
        y_train_dict['reg_6h'], y_train_dict['reg_12h'], y_train_dict['reg_24h'],
        y_train_dict['cls_6h'], y_train_dict['cls_12h'], y_train_dict['cls_24h']
    ],
    validation_data=(
        X_val_in,
        [
            y_val_dict['reg_6h'], y_val_dict['reg_12h'], y_val_dict['reg_24h'],
            y_val_dict['cls_6h'], y_val_dict['cls_12h'], y_val_dict['cls_24h']
        ]
    ),
    sample_weight=[
        None, None, None,
        sample_weight_train['cls_6h'], sample_weight_train['cls_12h'], sample_weight_train['cls_24h']
    ],
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=cbs,
    verbose=1
)

# attempt to get best epoch recorded
best_epoch_approx = None
if os.path.exists(best_epoch_file):
    try:
        best_epoch_approx = int(open(best_epoch_file).read().strip())
    except Exception:
        best_epoch_approx = None

if best_epoch_approx is None:
    best_epoch_approx = np.argmin(history.history.get('val_loss', [np.inf])) + 1

print(f"\n🏆 Best epoch (approx): {best_epoch_approx}")

# -----------------------------
# EVALUATION & REPORT
# -----------------------------
print("\n🔍 Evaluating best model...")
best_model = keras.models.load_model(ckpt_path, compile=True)

preds = best_model.predict(X_val_in, verbose=0)
# preds is a list corresponding to outputs
pred_reg_6 = preds[0].reshape(-1)
pred_reg_12 = preds[1].reshape(-1)
pred_reg_24 = preds[2].reshape(-1)
pred_cls_6 = preds[3].reshape(-1)
pred_cls_12 = preds[4].reshape(-1)
pred_cls_24 = preds[5].reshape(-1)

report_lines = []
for i, (h, y_true_reg, y_pred_reg, y_true_cls, y_pred_cls) in enumerate([
    ("6h", y_val_reg[:,0], pred_reg_6, y_val_cls[:,0], pred_cls_6),
    ("12h", y_val_reg[:,1], pred_reg_12, y_val_cls[:,1], pred_cls_12),
    ("24h", y_val_reg[:,2], pred_reg_24, y_val_cls[:,2], pred_cls_24),
]):
    rmse = np.sqrt(mean_squared_error(y_true_reg, y_pred_reg))
    acc = accuracy_score(y_true_cls, (y_pred_cls > 0.5).astype(int))
    line = f"{h}: RMSE={rmse:.6f}, DIR_ACC={acc:.4f}"
    report_lines.append(line)
    print("  ", line)

# Save predictions & report
report_path = SAVE_DIR / "training_report.txt"
with open(report_path, "w") as f:
    f.write(f"BNBUSDT Phase6E Multi LSTM — Improved Report\n")
    f.write("=" * 60 + "\n")
    f.write(f"Best Epoch (approx): {best_epoch_approx}\n\n")
    for line in report_lines:
        f.write(line + "\n")

# optionally save validation predictions (numpy)
preds_save = {
    "pred_reg_6": pred_reg_6,
    "pred_reg_12": pred_reg_12,
    "pred_reg_24": pred_reg_24,
    "pred_cls_6": pred_cls_6,
    "pred_cls_12": pred_cls_12,
    "pred_cls_24": pred_cls_24,
    "y_val_reg": y_val_reg,
    "y_val_cls": y_val_cls,
}
np.savez_compressed(SAVE_DIR / "val_preds_and_truth.npz", **preds_save)

print(f"\n✅ Report saved to {report_path}")
print(f"✅ Validation predictions saved to {SAVE_DIR / 'val_preds_and_truth.npz'}")

# done
print('\nAll finished.')
