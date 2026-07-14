# train_eth_phase7_transformer_1h_optionB_v3.py
"""
Phase-7S (Option B) — Transformer 1h trainer (Optimized for 83%+ DIR_ACC)
- Implements anti-overfitting measures: Pre-Norm, Stochastic Depth, AdamW + Cosine LR, Data Augmentation, Label Smoothing.
- Purpose: improve val DIR_ACC to 83%+ by increasing model capacity and tuning regularization/LR.
- Saves:
    models/ETHUSDT/ETHUSDT_phase7S_transformer_1h_optionB_v3/best_model.h5
    models/ETHUSDT/ETHUSDT_phase7S_transformer_1h_optionB_v3/scaler_and_cols.pkl
    models/ETHUSDT/ETHUSDT_phase7S_transformer_1h_optionB_v3/training_history.csv
    models/ETHUSDT/ETHUSDT_phase7S_transformer_1h_optionB_v3/training_report.txt
- Designed to plug into your existing dataset layout; adjust DATA_FILE if needed.
"""
import os
import traceback
from pathlib import Path
import numpy as np
import pandas as pd
import pickle
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, mean_squared_error

# -------------------------
# Config (tweakable)
# -------------------------
SYMBOL = "ETHUSDT"
# Update DATA_FILE path to point to the unzipped data location
DATA_FILE = Path(f"datasets/processed/{SYMBOL}/processed_phase7S_single/{SYMBOL}_phase7S_single.parquet")
OUT_DIR = Path(f"models/{SYMBOL}/{SYMBOL}_phase7S_transformer_1h_optionB_v3")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# training hyperparams
CFG = {
    "SEQ_LEN": int(os.environ.get("SEQ_LEN", 32)),
    "BATCH": int(os.environ.get("BATCH", 32)), # Increased batch size
    "EPOCHS": int(os.environ.get("EPOCHS", 30)), # Increased epochs for Cosine LR
    "LR": float(os.environ.get("LR", 1e-3)), # Increased base LR for AdamW
    "WEIGHT_DECAY": float(os.environ.get("L2", 1e-4)), # L2 regularization
    "D_MODEL": int(os.environ.get("D_MODEL", 128)), # Increased model dimension
    "NUM_HEADS": int(os.environ.get("NUM_HEADS", 8)), # Increased number of heads
    "FF_DIM": int(os.environ.get("FF_DIM", 512)), # Increased feed-forward dimension
    "NUM_LAYERS": int(os.environ.get("NUM_LAYERS", 6)), # Increased number of layers
    "DROPOUT": float(os.environ.get("DROPOUT", 0.1)), # General dropout
    "ATTN_DROPOUT": float(os.environ.get("ATTN_DROPOUT", 0.1)), # Attention dropout
    "FFN_DROPOUT": float(os.environ.get("FFN_DROPOUT", 0.1)), # FFN dropout
    "LABEL_SMOOTH": float(os.environ.get("LABEL_SMOOTH", 0.1)), # Increased label smoothing
    "PATIENCE": int(os.environ.get("PATIENCE", 10)), # Increased patience for early stopping
    "CLIPNORM": float(os.environ.get("CLIPNORM", 1.0)),
    "STOCHASTIC_DEPTH_RATE": float(os.environ.get("STOCHASTIC_DEPTH_RATE", 0.3)), # Stochastic Depth Rate
    "GAUSSIAN_NOISE_STD": float(os.environ.get("GAUSSIAN_NOISE_STD", 0.01)), # Gaussian Noise for Augmentation
    "FEATURE_DROPOUT_RATE": float(os.environ.get("FEATURE_DROPOUT_RATE", 0.1)), # Feature Dropout for Augmentation
}

HORIZON = "1h"

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)


# -------------------------
# Custom Layers (serializable)
# -------------------------
class PositionalEncoding(layers.Layer):
    def __init__(self, seq_len=None, d_model=None, **kwargs):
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

        positions = np.arange(seq_len)[:, np.newaxis]
        dims = np.arange(d_model)[np.newaxis, :]
        angle_rates = 1 / np.power(10000.0, (2 * (dims // 2)) / np.float32(d_model))
        angle_rads = positions * angle_rates

        angle_rads[:, 0::2] = np.sin(angle_rads[:, 0::2])
        angle_rads[:, 1::2] = np.cos(angle_rads[:, 1::2])

        self.pos_encoding = tf.constant(angle_rads[np.newaxis, ...], dtype=tf.float32)
        super().build(input_shape)

    def call(self, x):
        seq = tf.shape(x)[1]
        return x + self.pos_encoding[:, :seq, :]

class StochasticDepth(layers.Layer):
    def __init__(self, drop_rate, **kwargs):
        super().__init__(**kwargs)
        self.drop_rate = drop_rate

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"drop_rate": self.drop_rate})
        return cfg

    def call(self, x, training=None):
        if training:
            # Compute survival probability
            survival_rate = 1.0 - self.drop_rate
            
            # Generate a random number for each sample in the batch
            # Shape (batch_size, 1, 1) to broadcast across sequence and feature dimensions
            r = tf.random.uniform(shape=(tf.shape(x)[0], 1, 1), dtype=x.dtype)
            
            # Create a binary mask: 1 if layer survives, 0 if layer drops
            mask = tf.cast(r >= self.drop_rate, x.dtype)
            
            # Scale the output by the survival rate to maintain expected value
            # This is the key difference from standard dropout: we scale by survival_rate
            # instead of 1.0 / survival_rate (which is done in standard dropout)
            # The scaling is applied to the surviving layer's output.
            return (x * mask) / survival_rate
        return x


# -------------------------
# Data Augmentation Layers
# -------------------------
class GaussianNoiseLayer(layers.Layer):
    def __init__(self, stddev, **kwargs):
        super().__init__(**kwargs)
        self.stddev = stddev

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"stddev": self.stddev})
        return cfg

    def call(self, inputs, training=None):
        if training:
            noise = tf.random.normal(shape=tf.shape(inputs), mean=0.0, stddev=self.stddev, dtype=inputs.dtype)
            return inputs + noise
        return inputs

class FeatureDropout(layers.Layer):
    def __init__(self, rate, **kwargs):
        super().__init__(**kwargs)
        self.rate = rate

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"rate": self.rate})
        return cfg

    def call(self, inputs, training=None):
        if training:
            # The noise_shape is set to (batch_size, 1, features) to ensure the same features are dropped across all time steps
            # This is a common way to implement feature dropout in Keras
            noise_shape = (tf.shape(inputs)[0], 1, tf.shape(inputs)[2])
            return layers.Dropout(self.rate, noise_shape=noise_shape)(inputs, training=training)
        return inputs

# -------------------------
# Transformer encoder block (Pre-Norm)
# -------------------------
def transformer_encoder_block(d_model, num_heads, ff_dim, dropout, attn_dropout, ffn_dropout, l2, layer_idx, num_layers, stochastic_depth_rate):
    
    # Calculate drop rate for this layer (linear decay from 0 to stochastic_depth_rate)
    # This is a common practice in deep networks like ResNets and Transformers
    layer_drop_rate = stochastic_depth_rate * (layer_idx / num_layers)
    
    def block(x_in):
        # --- Pre-Norm 1: Attention Sub-layer ---
        norm1 = layers.LayerNormalization(epsilon=1e-6)(x_in)
        
        # Multi-Head Attention
        attn = layers.MultiHeadAttention(num_heads=num_heads, key_dim=d_model // num_heads,
                                         dropout=attn_dropout)(norm1, norm1)
        attn = layers.Dropout(dropout)(attn)
        
        # Residual connection + Stochastic Depth
        if layer_drop_rate > 0:
            attn = StochasticDepth(layer_drop_rate)(attn)
        out1 = x_in + attn

        # --- Pre-Norm 2: Feed-forward Sub-layer ---
        norm2 = layers.LayerNormalization(epsilon=1e-6)(out1)
        
        # Feed-forward
        ff = layers.Dense(ff_dim, activation="relu",
                          kernel_regularizer=regularizers.l2(l2))(norm2)
        ff = layers.Dropout(ffn_dropout)(ff)
        ff = layers.Dense(d_model, kernel_regularizer=regularizers.l2(l2))(ff)
        ff = layers.Dropout(ffn_dropout)(ff)
        
        # Residual connection + Stochastic Depth
        if layer_drop_rate > 0:
            ff = StochasticDepth(layer_drop_rate)(ff)
        out2 = out1 + ff
        
        return out2
    return block


# -------------------------
# Data loading / preprocessing
# -------------------------
def load_df(path=DATA_FILE):
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")
            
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
    ffn_dropout = cfg["FFN_DROPOUT"]
    l2 = cfg["WEIGHT_DECAY"]
    stochastic_depth_rate = cfg["STOCHASTIC_DEPTH_RATE"]

    inp = layers.Input(shape=(seq_len, n_features), name="input_seq")
    
    # --- Data Augmentation (applied only during training) ---
    x = GaussianNoiseLayer(cfg["GAUSSIAN_NOISE_STD"])(inp)
    x = FeatureDropout(cfg["FEATURE_DROPOUT_RATE"])(x)
    
    # project input to d_model
    proj = layers.Dense(d_model, activation=None, kernel_regularizer=regularizers.l2(l2))(x)
    proj = PositionalEncoding(seq_len=seq_len, d_model=d_model)(proj)

    x = proj
    for i in range(num_layers):
        x = transformer_encoder_block(d_model, num_heads, ff_dim, droput, attn_dropout, ffn_dropout, l2, i + 1, num_layers, stochastic_depth_rate)(x)

    # Final Layer Normalization (Post-Norm for the entire stack)
    x = layers.LayerNormalization(epsilon=1e-6)(x)
    
    # pooling: take last time-step representation
    last = layers.Lambda(lambda z: z[:, -1, :])(x)

    # Increased capacity in the dense layers
    last = layers.Dropout(ffn_dropout)(last)
    last = layers.Dense(d_model, activation="relu", kernel_regularizer=regularizers.l2(l2))(last)
    last = layers.Dropout(ffn_dropout)(last)
    last = layers.Dense(d_model // 2, activation="relu", kernel_regularizer=regularizers.l2(l2))(last)
    last = layers.Dropout(ffn_dropout)(last)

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
    
    # --- Cosine Decay with Warmup Scheduler ---
    total_steps = int(n * (1 - 0.15) / CFG["BATCH"]) * CFG["EPOCHS"]
    warmup_steps = int(total_steps * 0.1) # 10% of total steps for warmup
    
    lr_schedule = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=CFG["LR"],
        decay_steps=total_steps - warmup_steps,
        alpha=1e-6 # Minimum LR
    )
    
    # Custom Warmup Schedule Class
    class WarmupCosineDecay(tf.keras.optimizers.schedules.LearningRateSchedule):
        def __init__(self, initial_lr, warmup_steps, decay_schedule):
            super().__init__()
            self.initial_lr = initial_lr
            self.warmup_steps = tf.cast(warmup_steps, tf.float32)
            self.decay_schedule = decay_schedule

        def __call__(self, step):
            step = tf.cast(step, tf.float32)
            
            # Use tf.where for conditional logic in the graph
            is_warmup = tf.less(step, self.warmup_steps)
            
            warmup_lr = self.initial_lr * (step / self.warmup_steps)
            decay_lr = self.decay_schedule(step - self.warmup_steps)
            
            return tf.where(is_warmup, warmup_lr, decay_lr)

        def get_config(self):
            return {
                "initial_lr": self.initial_lr,
                "warmup_steps": self.warmup_steps,
                "decay_schedule": self.decay_schedule
            }

    lr_schedule_fn = WarmupCosineDecay(
        initial_lr=CFG["LR"],
        warmup_steps=warmup_steps,
        decay_schedule=lr_schedule
    )

    # compile with AdamW, label smoothing for classification
    optimizer = tf.keras.optimizers.AdamW(
        learning_rate=lr_schedule_fn, 
        weight_decay=CFG["WEIGHT_DECAY"], 
        clipnorm=CFG["CLIPNORM"]
    )
    bce = tf.keras.losses.BinaryCrossentropy(label_smoothing=CFG["LABEL_SMOOTH"])
    model.compile(
        optimizer=optimizer,
        loss={"regression": "mse", "classification": bce},
        loss_weights={"regression": 1.0, "classification": 0.8},
        metrics={"classification": "accuracy"}
    )

    model.summary()

    # datasets (Sequence Cropping is implicitly handled by the time-series windowing)
    train_ds = tf.data.Dataset.from_tensor_slices((Xtr, {"regression": ytr_reg, "classification": ytr_dir}))
    train_ds = train_ds.shuffle(2000).batch(CFG["BATCH"]).prefetch(tf.data.AUTOTUNE)
    val_ds = tf.data.Dataset.from_tensor_slices((Xv, {"regression": yv_reg, "classification": yv_dir})).batch(CFG["BATCH"]).prefetch(tf.data.AUTOTUNE)

    # callbacks
    ckpt = OUT_DIR / "best_model.h5"
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(str(ckpt), monitor="val_classification_accuracy", mode="max", save_best_only=True, verbose=1),
        tf.keras.callbacks.EarlyStopping(monitor="val_classification_accuracy", mode="max", patience=CFG["PATIENCE"], restore_best_weights=True, verbose=1),
    ]

    # training (catch OOM)
    try:
        hist = model.fit(train_ds, validation_data=val_ds, epochs=CFG["EPOCHS"], callbacks=callbacks, verbose=1)
    except tf.errors.ResourceExhaustedError:
        print("OOM encountered: try reducing SEQ_LEN, BATCH or NUM_LAYERS / D_MODEL")
        raise

    # save artifacts
    with open(OUT_DIR / "scaler_and_cols.pkl", "wb") as f:
        pickle.dump({"scaler": scaler, "feature_cols": feature_cols, "seq_len": seq_len}, f)
    pd.DataFrame(hist.history).to_csv(OUT_DIR / "training_history.csv", index=False)

    # evaluate on validation set (best weights should be restored)
    custom_objects = {
        "PositionalEncoding": PositionalEncoding,
        "StochasticDepth": StochasticDepth,
        "GaussianNoiseLayer": GaussianNoiseLayer,
        "FeatureDropout": FeatureDropout,
        "WarmupCosineDecay": WarmupCosineDecay # Required for loading the optimizer state
    }
    best = tf.keras.models.load_model(str(ckpt), custom_objects=custom_objects)
    
    # Re-evaluate on validation set
    loss, reg_loss, clf_loss, clf_acc = best.evaluate(val_ds, verbose=0)
    
    preds = best.predict(Xv, verbose=0)
    pred_reg = preds[0].flatten()
    pred_clf = preds[1].flatten()
    rmse = mean_squared_error(yv_reg, pred_reg, squared=False)
    acc = accuracy_score(yv_dir, (pred_clf >= 0.5).astype(int))

    lines = [
        "Stage-1 Option-B (1h) V3 training report (Optimized for 83%+)",
        f"Config: {CFG}",
        f"Samples: total={n}, train={len(Xtr)}, val={len(Xv)}",
        f"Validation Loss: {loss:.6f}",
        f"Validation Classification Accuracy (Keras Metric): {clf_acc:.4f}",
        f"1h RMSE (Manual): {rmse:.6f}",
        f"1h DIR_ACC (Manual): {acc:.4f}",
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