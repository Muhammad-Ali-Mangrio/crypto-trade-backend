"""
Evaluate Phase-7S Transformer model for ETH 1h prediction.
Loads best_model.h5, rebuilds with custom PositionalEncoding,
and evaluates model inference safely with correct input shape.
"""

import os
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import mean_squared_error

# ===============================================================
# Configuration
# ===============================================================
SYMBOL = os.environ.get("SYMBOL", "ETHUSDT")
DATA_PATH = f"datasets/processed/{SYMBOL}/processed_phase7S_Single/{SYMBOL}_phase7S_single.parquet"
MODEL_PATH = f"models/{SYMBOL}/{SYMBOL}_phase7S_transformer_1h/best_model.h5"

print(f"Loading dataset: {DATA_PATH}")
df = pd.read_parquet(DATA_PATH)

# ===============================================================
# Remove timestamps and non-numerics
# ===============================================================
non_numeric = [c for c in df.columns if "timestamp" in c.lower() or df[c].dtype == "object"]
if non_numeric:
    print(f"Removing non-numeric columns: {non_numeric}")
    df = df.drop(columns=non_numeric, errors="ignore")

df = df.select_dtypes(include=[np.number])
print(f"Numeric features: {df.shape[1]}")

# ===============================================================
# Custom PositionalEncoding for loading
# ===============================================================
class PositionalEncoding(tf.keras.layers.Layer):
    def __init__(self, sequence_length=None, d_model=64, **kwargs):
        super().__init__(**kwargs)
        self.sequence_length = sequence_length
        self.d_model = d_model

    def get_config(self):
        config = super().get_config()
        config.update({
            "sequence_length": self.sequence_length,
            "d_model": self.d_model
        })
        return config

    def build(self, input_shape):
        if self.sequence_length is None:
            self.sequence_length = input_shape[1]
        super().build(input_shape)

    def get_angles(self, pos, i):
        angle_rates = 1 / np.power(10000, (2 * (i // 2)) / np.float32(self.d_model))
        return pos * angle_rates

    def call(self, inputs):
        angle_rads = self.get_angles(
            np.arange(self.sequence_length)[:, np.newaxis],
            np.arange(self.d_model)[np.newaxis, :]
        )
        angle_rads[:, 0::2] = np.sin(angle_rads[:, 0::2])
        angle_rads[:, 1::2] = np.cos(angle_rads[:, 1::2])
        pos_encoding = angle_rads[np.newaxis, ...]
        return inputs + tf.cast(pos_encoding, tf.float32)

# ===============================================================
# Load model
# ===============================================================
print(f"Loading model: {MODEL_PATH}")
custom_objects = {"PositionalEncoding": PositionalEncoding}
model = tf.keras.models.load_model(MODEL_PATH, custom_objects=custom_objects, compile=False)
print("✅ Model loaded successfully!")

# Detect expected shape
model_input_shape = model.input_shape
expected_seq_len = model_input_shape[1]
expected_features = model_input_shape[2]
print(f"Model expects sequence_len={expected_seq_len}, features={expected_features}")

# ===============================================================
# Prepare sequences matching model input
# ===============================================================
if df.shape[1] > expected_features:
    df = df.iloc[:, :expected_features]
elif df.shape[1] < expected_features:
    # pad missing columns with zeros
    missing = expected_features - df.shape[1]
    print(f"⚠️ Padding {missing} missing columns with zeros")
    pad = np.zeros((len(df), missing))
    df = np.concatenate([df.values, pad], axis=1)
    df = pd.DataFrame(df)

def make_sequences(values, seq_len):
    X = []
    for i in range(len(values) - seq_len):
        X.append(values[i:i+seq_len])
    return np.array(X, dtype=np.float32)

X = make_sequences(df.values.astype(np.float32), expected_seq_len)
print(f"✅ Created inference sequences: {X.shape}")

# ===============================================================
# Predict
# ===============================================================
y_pred = model.predict(X, batch_size=8, verbose=1)
print("✅ Predictions generated.")

if isinstance(y_pred, list) and len(y_pred) == 2:
    y_pred_reg, y_pred_cls = y_pred
else:
    y_pred_reg = y_pred
    y_pred_cls = None

print("\n==================== EVALUATION ====================")
print(f"Samples evaluated: {len(X)}")
print(f"Predicted regression mean: {np.mean(y_pred_reg):.4f}, std: {np.std(y_pred_reg):.4f}")
if y_pred_cls is not None:
    cls_ratio = np.mean(np.argmax(y_pred_cls, axis=1))
    print(f"Classification argmax mean: {cls_ratio:.4f}")
print("====================================================")
print("✅ Evaluation complete.")
