"""
Reconstruct BNB Phase-7S Transformer model, load weights-only H5, save full .keras
Place this in project root (same level as 'models/' and 'data/') and run:
    python reconstruct_bnb_phase7s_and_save_keras.py
This will NOT delete your best_model.h5. It will create best_model.keras next to it.
"""

from pathlib import Path
import joblib
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers
import traceback
import sys

# --- Change these if your model lives in a different place ---
MODEL_DIR = Path("models/BNBUSDT/BNBUSDT_phase7S_transformer_1h_Final")
H5_PATH = MODEL_DIR / "best_model.h5"
KERAS_PATH = MODEL_DIR / "best_model.keras"
SCALER_PKL = MODEL_DIR / "scaler_and_cols.pkl"

if not MODEL_DIR.exists():
    print("Error: MODEL_DIR does not exist:", MODEL_DIR)
    sys.exit(1)

if not H5_PATH.exists():
    print("Error: weights file not found:", H5_PATH)
    sys.exit(1)

if not SCALER_PKL.exists():
    print("Warning: scaler_and_cols.pkl not found at", SCALER_PKL)
    print("We'll try to proceed by using default seq_len=24 and n_features inferred from training file (105).")
    seq_len = 24
    n_features = 105
else:
    meta = joblib.load(SCALER_PKL)
    seq_len = int(meta.get("seq_len", 24))
    feature_cols = meta.get("feature_cols", None)
    if feature_cols:
        n_features = len(feature_cols)
    else:
        n_features = int(meta.get("n_features", 105))

print(f"Metadata: seq_len={seq_len}, n_features={n_features}, model_dir={MODEL_DIR}")

# -------------------------
# Recreate PositionalEncoding and transformer pieces (copied from your training file)
# -------------------------
class PositionalEncoding(layers.Layer):
    def __init__(self, seq_len=None, d_model=None, **kwargs):
        super().__init__(**kwargs)
        self.seq_len = seq_len
        self.d_model = d_model

    def build(self, input_shape):
        seq_len_local = self.seq_len or input_shape[1]
        d_model_local = self.d_model or input_shape[2]
        positions = np.arange(seq_len_local)[:, np.newaxis]
        dims = np.arange(d_model_local)[np.newaxis, :]
        angles = 1 / np.power(10000, (2 * (dims // 2)) / d_model_local)
        angle_rads = positions * angles
        angle_rads[:, 0::2] = np.sin(angle_rads[:, 0::2])
        angle_rads[:, 1::2] = np.cos(angle_rads[:, 1::2])
        self.pos_encoding = tf.constant(angle_rads[np.newaxis, ...], dtype=tf.float32)

    def call(self, x):
        return x + self.pos_encoding[:, :tf.shape(x)[1], :]

def transformer_encoder(d_model, num_heads, ff_dim, dropout, attn_dropout, l2):
    # same key_dim computation as in your training script
    key_dim = max(1, d_model // max(1, num_heads))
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

# -------------------------
# Build model function (mirrors your training script)
# -------------------------
def build_model(n_features, seq_len):
    # CFG used during training (keep consistent)
    CFG = {
        "D_MODEL": 64,
        "NUM_HEADS": 2,
        "FF_DIM": 128,
        "NUM_LAYERS": 2,
        "DROPOUT": 0.18,
        "ATTN_DROPOUT": 0.08,
        "WEIGHT_DECAY": 6e-5,
        "FFN_DROPOUT": 0.22,
    }

    inp = layers.Input(shape=(seq_len, n_features), name="inp_seq")
    x = layers.TimeDistributed(layers.Dense(CFG["D_MODEL"], kernel_regularizer=regularizers.l2(CFG["WEIGHT_DECAY"])))(inp)
    x = PositionalEncoding(seq_len=seq_len, d_model=CFG["D_MODEL"])(x)
    for _ in range(CFG["NUM_LAYERS"]):
        x = transformer_encoder(CFG["D_MODEL"], CFG["NUM_HEADS"], CFG["FF_DIM"], CFG["DROPOUT"], CFG["ATTN_DROPOUT"], CFG["WEIGHT_DECAY"])(x)
    x = layers.LayerNormalization()(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(384, activation="relu")(x)
    x = layers.Dropout(CFG["FFN_DROPOUT"])(x)
    x = layers.Dense(192, activation="relu")(x)
    x = layers.Dropout(CFG["FFN_DROPOUT"])(x)

    reg = layers.Dense(1, name="regression")(x)
    clf = layers.Dense(1, activation="sigmoid", name="classification")(x)
    return keras.Model(inputs=inp, outputs=[reg, clf])

# -------------------------
# Reconstruct -> load weights -> save as .keras
# -------------------------
try:
    print("Building model with build_model(n_features, seq_len)...")
    model = build_model(n_features, seq_len)
    model.summary()

    print("Attempting to load weights from:", H5_PATH)
    # H5 contains weights only (save_weights_only=True in training), so use load_weights
    model.load_weights(str(H5_PATH))
    print("Weights loaded successfully.")

    print("Saving full model to:", KERAS_PATH)
    # Save in native Keras format
    model.save(str(KERAS_PATH))
    print("Saved .keras model successfully. Existing .h5 file was not deleted.")

except Exception as e:
    print("=== Reconstruction failed ===")
    print("Exception:", e)
    traceback.print_exc()
    sys.exit(2)
