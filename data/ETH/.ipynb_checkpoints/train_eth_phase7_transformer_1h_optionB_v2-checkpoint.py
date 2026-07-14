# data/ETH/train_eth_phase7_transformer_1h_optionB_v2.py
"""
Phase-7S (Option B) — Transformer 1h trainer (Optimized for 83%+ DIR_ACC)
- Purpose: improve val DIR_ACC to 83%+ by increasing model capacity and tuning regularization/LR.
- Saves:
    models/ETHUSDT/ETHUSDT_phase7S_transformer_1h_optionB_v2/best_model.h5
    models/ETHUSDT/ETHUSDT_phase7S_transformer_1h_optionB_v2/scaler_and_cols.pkl
    models/ETHUSDT/ETHUSDT_phase7S_transformer_1h_optionB_v2/training_history.csv
- Designed to plug into your existing dataset layout; adjust DATA_FILE if needed.
"""
import os
import traceback
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, mean_squared_error

# -------------------------
# Config (tweakable)
# -------------------------
SYMBOL = "ETHUSDT"
DATA_FILE = Path(f"datasets/processed/{SYMBOL}/processed_phase7S_single/{SYMBOL}_phase7S_single.parquet")
OUT_DIR = Path(f"models/{SYMBOL}/{SYMBOL}_phase7S_transformer_1h_optionB_v2")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# training hyperparams
CFG = {
    "SEQ_LEN": int(os.environ.get("SEQ_LEN", 32)),
    "BATCH": int(os.environ.get("BATCH", 16)), # Increased batch size for faster training and better gradient estimate
    "EPOCHS": int(os.environ.get("EPOCHS", 15)), # Increased epochs to allow for more training time
    "LR": float(os.environ.get("LR", 5e-4)), # Increased LR
    "WEIGHT_DECAY": float(os.environ.get("L2", 5e-5)), # Reduced L2 regularization
    "D_MODEL": int(os.environ.get("D_MODEL", 64)), # Increased model dimension
    "NUM_HEADS": int(os.environ.get("NUM_HEADS", 4)), # Increased number of heads
    "FF_DIM": int(os.environ.get("FF_DIM", 128)), # Increased feed-forward dimension
    "NUM_LAYERS": int(os.environ.get("NUM_LAYERS", 3)), # Increased number of layers
    "DROPOUT": float(os.environ.get("DROPOUT", 0.15)), # Reduced dropout
    "ATTN_DROPOUT": float(os.environ.get("ATTN_DROPOUT", 0.10)), # Reduced attention dropout
    "FFN_DROPOUT": float(os.environ.get("FFN_DROPOUT", 0.15)), # Reduced FFN dropout
    "LABEL_SMOOTH": float(os.environ.get("LABEL_SMOOTH", 0.01)), # Reduced label smoothing
    "PATIENCE": int(os.environ.get("PATIENCE", 5)), # Increased patience for early stopping
    "CLIPNORM": float(os.environ.get("CLIPNORM", 1.0)),
}

HORIZON = "1h"

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)


# -------------------------
# Positional Encoding (serializable)
# -------------------------
class PositionalEncoding(layers.Layer):
    def __init__(self, seq_len=None, d_model=None, **kwargs):
        # accept optional seq_len/d_model for serialization convenience
        super().__init__(**kwargs)
        self.seq_len = seq_len
        self.d_model = d_model

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"seq_len": self.seq_len, "d_model": self.d_model})
        return cfg

    def build(self, input_shape):
        seq_len = int(self.seq_len or input_shape[1])
        d_model = int(self.d_model or input_shape[2])

        positions = np.arange(seq_len)[:, np.newaxis]  # (seq_len, 1)
        dims = np.arange(d_model)[np.newaxis, :]       # (1, d_model)
        angle_rates = 1 / np.power(10000.0, (2 * (dims // 2)) / np.float32(d_model))
        angle_rads = positions * angle_rates  # (seq_len, d_model)

        # apply sin to even indices in the array; cos to odd indices
        angle_rads[:, 0::2] = np.sin(angle_rads[:, 0::2])
        angle_rads[:, 1::2] = np.cos(angle_rads[:, 1::2])

        self.pos_encoding = tf.constant(angle_rads[np.newaxis, ...], dtype=tf.float32)  # (1, seq_len, d_model)
        super().build(input_shape)

    def call(self, x):
        # x shape: (batch, seq_len, d_model)
        seq = tf.shape(x)[1]
        return x + self.pos_encoding[:, :seq, :]


# -------------------------
# Transformer encoder block
# -------------------------
def transformer_encoder_block(d_model, num_heads, ff_dim, dropout, attn_dropout, l2):
    def block(x_in):
        # Multi-Head Attention
        attn = layers.MultiHeadAttention(num_heads=num_heads, key_dim=d_model // num_heads,
                                         dropout=attn_dropout)(x_in, x_in)
        attn = layers.Dropout(dropout)(attn)
        out1 = layers.LayerNormalization(epsilon=1e-6)(x_in + attn)

        # Feed-forward
        ff = layers.Dense(ff_dim, activation="relu",
                          kernel_regularizer=regularizers.l2(l2))(out1)
        ff = layers.Dropout(dropout if ff_dim >= d_model else CFG["FFN_DROPOUT"])(ff)
        ff = layers.Dense(d_model, kernel_regularizer=regularizers.l2(l2))(ff)
        ff = layers.Dropout(CFG["FFN_DROPOUT"])(ff)
        out2 = layers.LayerNormalization(epsilon=1e-6)(out1 + ff)
        return out2
    return block


# -------------------------
# Data loading / preprocessing
# -------------------------
def load_df(path=DATA_FILE):
    if not path.exists():
        # Try to find the file relative to the project root if it's not found directly
        project_root = Path(__file__).parent.parent.parent
        alt_path = project_root / path
        if alt_path.exists():
            path = alt_path
        else:
            raise FileNotFoundError(f"Data file not found: {path} or {alt_path}")
            
    df = pd.read_parquet(path)
    return df


def prepare_xy(df, seq_len):
    # drop timestamp-like columns
    tscols = [c for c in df.columns if "timestamp" in c.lower() or "open_time" in c.lower() or c.lower() == "date"]
    df_num = df.drop(columns=tscols, errors="ignore").copy()

    tgt_pct = f"target_pct_{HORIZON}"
    tgt_dir = f"dir_{HORIZON}"
    if tgt_pct not in df_num.columns or tgt_dir not in df_num.columns:
        raise RuntimeError(f"Missing targets {tgt_pct} / {tgt_dir} in dataset")

    feature_cols = [c for c in df_num.columns if c not in (tgt_pct, tgt_dir)]
    X_all = df_num[feature_cols].astype(np.float32).values
    y_reg_all = df_num[[tgt_pct]].astype(np.float32).values.flatten()
    y_dir_all = df_num[[tgt_dir]].astype(np.float32).values.flatten()

    if len(X_all) <= seq_len:
        return None, None, None, None, None

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_all).astype(np.float32)

    Xs, Yr, Yd = [], [], []
    for i in range(len(X_scaled) - seq_len):
        Xs.append(X_scaled[i:i + seq_len])
        Yr.append(y_reg_all[i + seq_len])
        Yd.append(y_dir_all[i + seq_len])

    return np.array(Xs, dtype=np.float32), np.array(Yr, dtype=np.float32), np.array(Yd, dtype=np.float32), scaler, feature_cols


# -------------------------
# Build model
# -------------------------
def build_transformer_model(n_features, seq_len, cfg):
    d_model = cfg["D_MODEL"]
    num_heads = cfg["NUM_HEADS"]
    ff_dim = cfg["FF_DIM"]
    num_layers = cfg["NUM_LAYERS"]
    droput = cfg["DROPOUT"]
    attn_dropout = cfg["ATTN_DROPOUT"]
    l2 = cfg["WEIGHT_DECAY"]

    inp = layers.Input(shape=(seq_len, n_features), name="input_seq")
    # project input to d_model
    proj = layers.Dense(d_model, activation=None, kernel_regularizer=regularizers.l2(l2))(inp)
    proj = PositionalEncoding(seq_len=seq_len, d_model=d_model)(proj)

    x = proj
    for _ in range(num_layers):
        x = transformer_encoder_block(d_model, num_heads, ff_dim, droput, attn_dropout, l2)(x)

    # pooling: take last time-step representation (works well for price forecasting)
    x = layers.LayerNormalization(epsilon=1e-6)(x)
    last = layers.Lambda(lambda z: z[:, -1, :])(x)

    # Increased capacity in the dense layers
    last = layers.Dropout(cfg["FFN_DROPOUT"])(last)
    last = layers.Dense(128, activation="relu", kernel_regularizer=regularizers.l2(l2))(last) # Increased from 64 to 128
    last = layers.Dropout(cfg["FFN_DROPOUT"])(last)
    last = layers.Dense(64, activation="relu", kernel_regularizer=regularizers.l2(l2))(last) # Added a new dense layer
    last = layers.Dropout(cfg["FFN_DROPOUT"])(last)

    reg_out = layers.Dense(1, activation="linear", name="regression",
                           kernel_regularizer=regularizers.l2(l2))(last)
    clf_out = layers.Dense(1, activation="sigmoid", name="classification",
                           kernel_regularizer=regularizers.l2(l2))(last)

    model = keras.Model(inputs=inp, outputs=[reg_out, clf_out])
    return model


# -------------------------
# Training runner
# -------------------------
def run():
    print("Loading dataset:", DATA_FILE)
    df = load_df(DATA_FILE)

    seq_len = CFG["SEQ_LEN"]
    X, yreg, ydir, scaler, feature_cols = prepare_xy(df, seq_len=seq_len)
    if X is None:
        raise RuntimeError("Not enough rows to form sequences. Reduce SEQ_LEN, BATCH or produce more data.")

    n = len(X)
    split_idx = int((1 - 0.15) * n)
    Xtr, Xv = X[:split_idx], X[split_idx:]
    ytr_reg, yv_reg = yreg[:split_idx], yreg[split_idx:]
    ytr_dir, yv_dir = ydir[:split_idx], ydir[split_idx:]

    print(f"Data shapes -> Xtr: {Xtr.shape}, Xv: {Xv.shape}")

    # build model
    model = build_transformer_model(n_features=X.shape[2], seq_len=seq_len, cfg=CFG)
    # compile with AdamW, label smoothing for classification
    optimizer = tf.keras.optimizers.AdamW(learning_rate=CFG["LR"], weight_decay=CFG["WEIGHT_DECAY"], clipnorm=CFG["CLIPNORM"])
    bce = tf.keras.losses.BinaryCrossentropy(label_smoothing=CFG["LABEL_SMOOTH"])
    model.compile(
        optimizer=optimizer,
        loss={"regression": "mse", "classification": bce},
        loss_weights={"regression": 1.0, "classification": 0.8},
        metrics={"classification": "accuracy"}
    )

    model.summary()

    # datasets
    train_ds = tf.data.Dataset.from_tensor_slices((Xtr, {"regression": ytr_reg, "classification": ytr_dir}))
    train_ds = train_ds.shuffle(2000).batch(CFG["BATCH"]).prefetch(tf.data.AUTOTUNE)
    val_ds = tf.data.Dataset.from_tensor_slices((Xv, {"regression": yv_reg, "classification": yv_dir})).batch(CFG["BATCH"]).prefetch(tf.data.AUTOTUNE)

    # callbacks
    ckpt = OUT_DIR / "best_model.h5"
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(str(ckpt), monitor="val_loss", save_best_only=True, verbose=1),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=CFG["PATIENCE"], restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=3, factor=0.5, min_lr=1e-6, verbose=1) # Reduced patience for LR plateau
    ]

    # training (catch OOM)
    try:
        hist = model.fit(train_ds, validation_data=val_ds, epochs=CFG["EPOCHS"], callbacks=callbacks, verbose=1)
    except tf.errors.ResourceExhaustedError:
        print("OOM encountered: try reducing SEQ_LEN, BATCH or NUM_LAYERS / D_MODEL")
        raise

    # save artifacts
    joblib.dump({"scaler": scaler, "feature_cols": feature_cols, "seq_len": seq_len}, OUT_DIR / "scaler_and_cols.pkl")
    pd.DataFrame(hist.history).to_csv(OUT_DIR / "training_history.csv", index=False)

    # evaluate on validation set (best weights should be restored)
    best = tf.keras.models.load_model(str(ckpt), custom_objects={"PositionalEncoding": PositionalEncoding})
    preds = best.predict(Xv, verbose=0)
    pred_reg = preds[0].flatten()
    pred_clf = preds[1].flatten()
    rmse = mean_squared_error(yv_reg, pred_reg, squared=False)
    acc = accuracy_score(yv_dir, (pred_clf >= 0.5).astype(int))

    lines = [
        "Stage-1 Option-B (1h) V2 training report (Optimized for 83%+)",
        f"Config: {CFG}",
        f"Samples: total={n}, train={len(Xtr)}, val={len(Xv)}",
        f"1h RMSE = {rmse:.6f}",
        f"1h DIR_ACC = {acc:.4f}",
        f"Best model: {ckpt}",
    ]
    (OUT_DIR / "training_report.txt").write_text("\n".join(lines))
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    try:
        # Set memory growth to avoid OOM issues with increased model size
        gpus = tf.config.experimental.list_physical_devices('GPU')
        if gpus:
            try:
                # Currently, memory growth needs to be the same across GPUs
                for gpu in gpus:
                    tf.config.experimental.set_memory_growth(gpu, True)
            except RuntimeError as e:
                # Memory growth must be set before GPUs have been initialized
                print(e)
        
        run()
    except Exception as e:
        print("Training failed:")
        traceback.print_exc()
        raise
