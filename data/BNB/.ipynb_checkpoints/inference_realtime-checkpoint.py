"""
BNBUSDT Real-Time Inference (fixed + sanity checks + debug)
 - Registers custom PositionalEncoding and TransformerEncoderBlock with get_config()
 - Loads full .keras models when available; falls back to reconstruct+load_weights for transformer H5
 - Fetches live current price first, then uses recent klines to prepare model inputs
 - Prints debug info (raw outputs, feature shapes, feature names)
 - Auto-detects percent-vs-fraction outputs and clamps extreme returns
"""

import json
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import joblib
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers

# -----------------------
# CONFIG - adjust if needed
# -----------------------
SYMBOL = "BNBUSDT"
INTERVAL = "1h"            # candle interval used for features
KLIMIT = 300               # number of klines to fetch for features (kept large to allow seq padding)

# Paths (adjust if your layout differs)
MODEL_1H_KERAS = Path("models/BNBUSDT/BNBUSDT_phase7S_transformer_1h_Final/best_model.keras")
MODEL_1H_H5    = Path("models/BNBUSDT/BNBUSDT_phase7S_transformer_1h_Final/best_model.h5")
SCALER_1H_PKL  = Path("models/BNBUSDT/BNBUSDT_phase7S_transformer_1h_Final/scaler_and_cols.pkl")

MODEL_MULTI_KERAS = Path("models/BNBUSDT/BNBUSDT_phase6E_multi/best_model.keras")
MODEL_MULTI_H5    = Path("models/BNBUSDT/BNBUSDT_phase6E_multi/best_model.h5")
SCALER_MULTI_PKL  = Path("models/BNBUSDT/BNBUSDT_phase6E_multi/scaler_and_cols.pkl")

# Safety / heuristics
MAX_ABS_RETURN = 0.25   # clamp any predicted return to +/- 25% by default
AUTO_DIVIDE_PERCENT_THRESHOLD = 1.0  # if |return| > this, try dividing by 100 (treat as percent)
WARN_IF_ABS_RETURN_GT = 0.1  # log a warning if abs(return) > 10%

# -----------------------
# Register custom layers (MUST match training code's parameter names!)
# -----------------------
@keras.saving.register_keras_serializable()
class PositionalEncoding(layers.Layer):
    def __init__(self, seq_len, d_model, **kwargs):
        super().__init__(**kwargs)
        self.seq_len = int(seq_len)
        self.d_model = int(d_model)

        positions = np.arange(self.seq_len)[:, np.newaxis]
        dims = np.arange(self.d_model)[np.newaxis, :]
        angles = 1 / np.power(10000, (2 * (dims // 2)) / float(self.d_model))
        angle_rads = positions * angles
        angle_rads[:, 0::2] = np.sin(angle_rads[:, 0::2])
        angle_rads[:, 1::2] = np.cos(angle_rads[:, 1::2])

        # store as tf.constant for fast addition
        self.pos_encoding = tf.constant(angle_rads[np.newaxis, ...], dtype=tf.float32)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"seq_len": self.seq_len, "d_model": self.d_model})
        return cfg

    def call(self, x):
        # x shape: (batch, seq_len, d_model)
        return x + self.pos_encoding[:, : tf.shape(x)[1], :]


@keras.saving.register_keras_serializable()
class TransformerEncoderBlock(layers.Layer):
    def __init__(self, d_model, num_heads, ff_dim, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.ff_dim = int(ff_dim)
        self.dropout = float(dropout)

        key_dim = max(1, self.d_model // max(1, self.num_heads))
        self.attn = layers.MultiHeadAttention(num_heads=self.num_heads, key_dim=key_dim, dropout=self.dropout)
        self.dropout1 = layers.Dropout(self.dropout)
        self.norm1 = layers.LayerNormalization()

        self.ffn = keras.Sequential(
            [layers.Dense(self.ff_dim, activation="relu"), layers.Dropout(self.dropout), layers.Dense(self.d_model)]
        )
        self.dropout2 = layers.Dropout(self.dropout)
        self.norm2 = layers.LayerNormalization()

    def get_config(self):
        cfg = super().get_config()
        cfg.update(
            {"d_model": self.d_model, "num_heads": self.num_heads, "ff_dim": self.ff_dim, "dropout": self.dropout}
        )
        return cfg

    def call(self, x, training=False):
        attn_out = self.attn(x, x, training=training)
        x = self.norm1(x + self.dropout1(attn_out, training=training))
        ff = self.ffn(x, training=training)
        x = self.norm2(x + self.dropout2(ff, training=training))
        return x


# -----------------------
# Network builder for transformer fallback (if weights-only h5)
# -----------------------
def build_transformer_fallback(n_features, seq_len, cfg=None):
    if cfg is None:
        cfg = {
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
    x = layers.TimeDistributed(layers.Dense(cfg["D_MODEL"], kernel_regularizer=regularizers.l2(cfg["WEIGHT_DECAY"])))(inp)
    x = PositionalEncoding(seq_len=seq_len, d_model=cfg["D_MODEL"])(x)
    for _ in range(cfg["NUM_LAYERS"]):
        x = TransformerEncoderBlock(
            d_model=cfg["D_MODEL"], num_heads=cfg["NUM_HEADS"], ff_dim=cfg["FF_DIM"], dropout=cfg["DROPOUT"]
        )(x)
    x = layers.LayerNormalization()(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(384, activation="relu")(x)
    x = layers.Dropout(cfg["FFN_DROPOUT"])(x)
    x = layers.Dense(192, activation="relu")(x)
    x = layers.Dropout(cfg["FFN_DROPOUT"])(x)
    reg = layers.Dense(1, name="regression")(x)
    clf = layers.Dense(1, activation="sigmoid", name="classification")(x)
    return keras.Model(inputs=inp, outputs=[reg, clf])


# -----------------------
# Binance helpers
# -----------------------
def fetch_current_price(symbol):
    """Return float current ticker price from Binance (best effort)."""
    url = "https://api.binance.com/api/v3/ticker/price"
    r = requests.get(url, params={"symbol": symbol}, timeout=8)
    r.raise_for_status()
    return float(r.json()["price"])


def fetch_binance_klines(symbol, interval, limit=300):
    url = "https://api.binance.com/api/v3/klines"
    r = requests.get(url, params={"symbol": symbol, "interval": interval, "limit": limit}, timeout=10)
    r.raise_for_status()
    data = r.json()
    df = pd.DataFrame(
        data,
        columns=[
            "open_time",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "close_time",
            "qav",
            "trades",
            "taker_base",
            "taker_qav",
            "ignore",
        ],
    )
    for c in ("open", "high", "low", "close", "volume"):
        df[c] = df[c].astype(float)
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms")
    df.set_index("open_time", inplace=True)
    return df[["open", "high", "low", "close", "volume"]]


# -----------------------
# Prepare model input using scaler metadata file
# -----------------------
def prepare_input_from_df(df_raw: pd.DataFrame, scaler_pkl: Path, required_seq_len: int):
    meta = joblib.load(scaler_pkl)
    scaler = meta["scaler"]
    cols = meta["feature_cols"]

    # Ensure columns exist in df_raw (create zeros for missing)
    df = df_raw.copy()
    missing_cols = [c for c in cols if c not in df.columns]
    if missing_cols:
        fill = pd.DataFrame(np.zeros((len(df), len(missing_cols))), columns=missing_cols, index=df.index)
        df = pd.concat([df, fill], axis=1)

    # make sure we preserve column order
    df = df[cols].astype(float)

    # if not enough rows, pad at top with last row values
    if len(df) < required_seq_len:
        pad_n = required_seq_len - len(df)
        last_row = df.iloc[[-1]].values.flatten()
        pad_df = pd.DataFrame([last_row] * pad_n, columns=df.columns)
        df = pd.concat([pad_df, df], ignore_index=True)
    else:
        df = df.reset_index(drop=True)

    scaled = scaler.transform(df.values)
    X = scaled[-required_seq_len:]  # last seq_len rows
    X = np.expand_dims(X.astype(np.float32), axis=0)  # (1, seq_len, n_features)
    return X, cols


# -----------------------
# Model loading helpers
# -----------------------
def load_1h_model():
    if not SCALER_1H_PKL.exists():
        raise FileNotFoundError(f"Missing scaler file: {SCALER_1H_PKL}")
    meta = joblib.load(SCALER_1H_PKL)
    seq_len = int(meta.get("seq_len", 24))
    feature_cols = meta.get("feature_cols")
    if feature_cols is None:
        raise KeyError("feature_cols missing in scaler pickle for 1h")
    n_features = len(feature_cols)

    custom_objects = {"PositionalEncoding": PositionalEncoding, "TransformerEncoderBlock": TransformerEncoderBlock}

    # prefer .keras full model
    if MODEL_1H_KERAS.exists():
        print("Loading full .keras transformer model:", MODEL_1H_KERAS)
        model = keras.models.load_model(str(MODEL_1H_KERAS), custom_objects=custom_objects, compile=False)
        return model, seq_len, n_features, feature_cols

    # try load_model from h5 (may contain config)
    if MODEL_1H_H5.exists():
        try:
            print("Attempting keras.load_model() on H5 (may contain full config):", MODEL_1H_H5)
            model = keras.models.load_model(str(MODEL_1H_H5), custom_objects=custom_objects, compile=False)
            return model, seq_len, n_features, feature_cols
        except Exception:
            print("H5 appears to be weights-only or failed to load config. Reconstructing architecture and loading weights.")
            model = build_transformer_fallback(n_features=n_features, seq_len=seq_len)
            model.load_weights(str(MODEL_1H_H5))
            print("Transformer weights loaded into reconstructed model.")
            return model, seq_len, n_features, feature_cols

    raise FileNotFoundError("No 1h model files found (.keras or .h5)")


def load_multi_model():
    if not SCALER_MULTI_PKL.exists():
        raise FileNotFoundError(f"Missing scaler file for multi model: {SCALER_MULTI_PKL}")
    meta = joblib.load(SCALER_MULTI_PKL)
    seq_len_meta = meta.get("seq_len", None)
    if seq_len_meta is None:
        # default to 1 if not present (many phase6E multi used timestep=1)
        seq_len = 1
    else:
        seq_len = int(seq_len_meta)

    feature_cols = meta.get("feature_cols")
    if feature_cols is None:
        raise KeyError("feature_cols missing in scaler pickle for multi")
    n_features = len(feature_cols)

    custom_objects = {"PositionalEncoding": PositionalEncoding, "TransformerEncoderBlock": TransformerEncoderBlock}

    if MODEL_MULTI_KERAS.exists():
        print("Loading full multi model (.keras):", MODEL_MULTI_KERAS)
        model = keras.models.load_model(str(MODEL_MULTI_KERAS), custom_objects=custom_objects, compile=False)
        return model, seq_len, n_features, feature_cols

    if MODEL_MULTI_H5.exists():
        try:
            print("Attempting keras.load_model() on multi H5 (may contain config):", MODEL_MULTI_H5)
            model = keras.models.load_model(str(MODEL_MULTI_H5), custom_objects=custom_objects, compile=False)
            return model, seq_len, n_features, feature_cols
        except Exception:
            raise RuntimeError(
                "Multi-model H5 appears to be weights-only. To load it we must reconstruct the exact architecture. "
                "Please provide a .keras full model for the multi model or the build function so I can add reconstruction."
            )

    raise FileNotFoundError("No multi model found (.keras or .h5) for phase6E multi.")


# -----------------------
# Heuristics: normalize/clamp outputs
# -----------------------
def normalize_return_guess(x):
    """
    Heuristics:
    - If absolute value is huge (> AUTO_DIVIDE_PERCENT_THRESHOLD) treat as percent and divide by 100.
    - Warn / clamp to MAX_ABS_RETURN.
    """
    r = float(x)
    orig = r
    if abs(r) > AUTO_DIVIDE_PERCENT_THRESHOLD:
        # probably percent like '13' meaning 13%
        r = r / 100.0
        print(f"WARNING: large raw return {orig:.6f} detected — auto-converted to fraction {r:.6f}")

    if abs(r) > WARN_IF_ABS_RETURN_GT:
        print(f"WARNING: predicted return magnitude large: {r:.4f}")

    # clamp
    if abs(r) > MAX_ABS_RETURN:
        print(f"WARNING: clamping predicted return {r:.4f} to +/-{MAX_ABS_RETURN:.2f}")
        r = np.sign(r) * MAX_ABS_RETURN
    return r


# -----------------------
# Prediction runner
# -----------------------
def predict_realtime():
    # 1) Fetch current ticker price first (real-time)
    try:
        current_price = fetch_current_price(SYMBOL)
    except Exception as e:
        print("WARN: could not fetch ticker price:", e)
        current_price = None

    # 2) load models
    model_1h, seq1, nfeat1, feat_cols_1h = load_1h_model()
    model_multi, seqm, nfeatm, feat_cols_multi = load_multi_model()

    # 3) fetch candles to prepare features
    df = fetch_binance_klines(SYMBOL, INTERVAL, limit=KLIMIT)

    # 4) prepare feature arrays and print debug info
    X1, cols1 = prepare_input_from_df(df.copy(), SCALER_1H_PKL, seq1)
    Xmulti, colsm = prepare_input_from_df(df.copy(), SCALER_MULTI_PKL, seqm)

    print("\n================ DEBUG INFO ================")
    print("DEBUG FEAT SHAPE 1H:", X1.shape)
    print("DEBUG FEAT NAMES 1H:", cols1)
    print("====================================================\n")

    # 5) run predictions (raw)
    pred1 = model_1h.predict(X1, verbose=0)
    print("DEBUG RAW 1H MODEL OUTPUT:", pred1)

    # parse 1h outputs
    if isinstance(pred1, (list, tuple)):
        reg_1h_raw = float(np.asarray(pred1[0]).flatten()[0])
        cls_1h_raw = float(np.asarray(pred1[1]).flatten()[0]) if len(pred1) > 1 else None
    else:
        arr = np.asarray(pred1)
        # if single 2D array with 1 col -> regression only
        if arr.ndim == 2 and arr.shape[1] == 1:
            reg_1h_raw = float(arr.flatten()[0])
            cls_1h_raw = None
        else:
            raise RuntimeError("Unexpected output shape from 1h model predict()")

    # apply heuristics
    reg_1h = normalize_return_guess(reg_1h_raw)
    cls_1h = None if cls_1h_raw is None else float(cls_1h_raw)

    # 6) multi preds
    print("\n================ DEBUG INFO (MULTI) ================")
    print("DEBUG FEAT SHAPE MULTI:", Xmulti.shape)
    print("DEBUG FEAT NAMES MULTI:", colsm)
    print("====================================================\n")

    multi_preds = model_multi.predict(Xmulti, verbose=0)
    print("DEBUG RAW MULTI MODEL OUTPUT:", multi_preds)

    # expected multi outputs: list [reg6, reg12, reg24, cls6, cls12, cls24]
    if isinstance(multi_preds, (list, tuple)):
        if len(multi_preds) >= 6:
            fut6_raw = float(np.asarray(multi_preds[0]).flatten()[0])
            fut12_raw = float(np.asarray(multi_preds[1]).flatten()[0])
            fut24_raw = float(np.asarray(multi_preds[2]).flatten()[0])
            d6_raw = float(np.asarray(multi_preds[3]).flatten()[0])
            d12_raw = float(np.asarray(multi_preds[4]).flatten()[0])
            d24_raw = float(np.asarray(multi_preds[5]).flatten()[0])
        else:
            raise RuntimeError("Multi model returned list but length < 6; expected [reg6,reg12,reg24,cls6,cls12,cls24].")
    else:
        arr = np.asarray(multi_preds)
        if arr.ndim == 2 and arr.shape[1] >= 6:
            fut6_raw = float(arr[0, 0]); fut12_raw = float(arr[0, 1]); fut24_raw = float(arr[0, 2])
            d6_raw = float(arr[0, 3]); d12_raw = float(arr[0, 4]); d24_raw = float(arr[0, 5])
        else:
            raise RuntimeError("Unexpected output from multi model predict(); supply a .keras multi model or provide build function.")

    # normalize/clamp multi returns
    fut6 = normalize_return_guess(fut6_raw)
    fut12 = normalize_return_guess(fut12_raw)
    fut24 = normalize_return_guess(fut24_raw)
    d6 = int(d6_raw >= 0.5)
    d12 = int(d12_raw >= 0.5)
    d24 = int(d24_raw >= 0.5)

    # 7) produce predicted prices
    last_close = float(df["close"].iloc[-1])
    base_price = current_price if current_price is not None else last_close

    result = {
        "symbol": SYMBOL,
        "base_price_now": float(base_price),
        "last_candle_close": float(last_close),
        "1h": {"return": reg_1h, "direction": (int(cls_1h >= 0.5) if cls_1h is not None else None), "predicted_price": float(base_price * (1 + reg_1h))},
        "6h": {"return": fut6, "direction": d6, "predicted_price": float(base_price * (1 + fut6))},
        "12h": {"return": fut12, "direction": d12, "predicted_price": float(base_price * (1 + fut12))},
        "24h": {"return": fut24, "direction": d24, "predicted_price": float(base_price * (1 + fut24))},
    }

    return result


# -----------------------
# CLI
# -----------------------
if __name__ == "__main__":
    try:
        out = predict_realtime()
        print(json.dumps(out, indent=2))
    except Exception as e:
        print("ERROR:", str(e))
        traceback.print_exc()
        raise
