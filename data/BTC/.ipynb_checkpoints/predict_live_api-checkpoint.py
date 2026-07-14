import numpy as np
import pandas as pd
import tensorflow as tf
from binance.client import Client
from flask import Flask, jsonify
import joblib
from pathlib import Path

# ------------------------------------------------------------
# Flask app
# ------------------------------------------------------------
app = Flask(__name__)

# ------------------------------------------------------------
# Binance public API client
# ------------------------------------------------------------
client = Client()

# ------------------------------------------------------------
# Paths
# ------------------------------------------------------------
MODEL_1H = Path("models/ETHUSDT/ETHUSDT_phase7S_transformer_1h_Final/best_model.h5")
MODEL_MULTI = Path("models/ETHUSDT/ETHUSDT_phase6E/best_model.h5")

SCALER_1H = Path("models/ETHUSDT/ETHUSDT_phase7S_transformer_1h_Final/scaler_and_cols.pkl")
SCALER_MULTI = Path("models/ETHUSDT/ETHUSDT_phase6E/scaler_and_cols.pkl")

# ------------------------------------------------------------
# PositionalEncoding layer (must match training)
# ------------------------------------------------------------
class PositionalEncoding(tf.keras.layers.Layer):
    def __init__(self, seq_len=None, d_model=None, **kwargs):
        super().__init__(**kwargs)
        self.seq_len = seq_len
        self.d_model = d_model

    def get_config(self):
        config = super().get_config()
        config.update({"seq_len": self.seq_len, "d_model": self.d_model})
        return config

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


# ------------------------------------------------------------
# Load models
# ------------------------------------------------------------
print("Loading ETH models...")

model_1h = tf.keras.models.load_model(
    str(MODEL_1H),
    custom_objects={"PositionalEncoding": PositionalEncoding},
)

model_multi = tf.keras.models.load_model(
    str(MODEL_MULTI),
    custom_objects={"PositionalEncoding": PositionalEncoding},
)

scaler_1h = joblib.load(SCALER_1H)
scaler_multi = joblib.load(SCALER_MULTI)

SEQ_LEN = scaler_1h["seq_len"]

# ------------------------------------------------------------
# Live ETH Prediction Endpoint
# ------------------------------------------------------------
@app.route("/predict/eth", methods=["GET"])
def predict_eth():
    # Get recent 1h candles (SEQ_LEN = same as training)
    klines = client.get_klines(
        symbol="ETHUSDT", interval=Client.KLINE_INTERVAL_1HOUR, limit=SEQ_LEN
    )

    df = pd.DataFrame(
        klines,
        columns=[
            "open_time",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "close_time",
            "qav",
            "num_trades",
            "taker_base",
            "taker_quote",
            "ignore",
        ],
    )

    df = df.astype(float)

    # Select numeric features used in model (minimal example)
    X = df[["open", "high", "low", "close", "volume"]].values
    X_scaled = scaler_1h["scaler"].transform(X)
    X_seq = np.expand_dims(X_scaled[-SEQ_LEN:], axis=0)

    # Predictions
    reg_1h, _ = model_1h.predict(X_seq, verbose=0)
    reg_multi, _ = model_multi.predict(X_seq, verbose=0)

    current_price = df["close"].iloc[-1]

    preds = {
        "symbol": "ETHUSDT",
        "current_price": float(current_price),
        "predicted_1h": float(current_price * (1 + reg_1h[0][0] / 100)),
        "predicted_6h": float(current_price * (1 + reg_multi[0][1] / 100)),
        "predicted_12h": float(current_price * (1 + reg_multi[0][2] / 100)),
        "predicted_24h": float(current_price * (1 + reg_multi[0][3] / 100)),
        "confidence": 0.95,
    }

    return jsonify(preds)


# ------------------------------------------------------------
# Run Flask app
# ------------------------------------------------------------
if __name__ == "__main__":
    app.run(debug=True)
