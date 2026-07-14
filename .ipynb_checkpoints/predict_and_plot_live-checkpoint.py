# predict_and_plot_live.py
"""
Unified live inference + plotting script.

Usage:
    python predict_and_plot_live.py ETHUSDT
or
    python -m predict_and_plot_live SYMBOL=ETHUSDT

Outputs:
 - Prints predicted direction/confidence and predicted price for horizons
 - Saves interactive Plotly HTML: ./predictions/<SYMBOL>_live_predictions.html
"""

import os
import sys
import json
from pathlib import Path
import time
import math
import joblib
import requests
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import mean_squared_error, accuracy_score
from sklearn.preprocessing import StandardScaler
import plotly.graph_objects as go
import plotly.express as px

# -------------------------- CONFIG (edit if needed) --------------------------
# Provide paths / defaults (we load models and scaler from these patterns)
MODEL_1H_DIR_TEMPLATE = "models/{SYMBOL}/{SYMBOL}_phase7S_transformer_1h_Final"     # directory containing best_model.h5 + scaler_and_cols.pkl
MODEL_MULTI_DIR_TEMPLATE = "models/{SYMBOL}/{SYMBOL}_phase6E"                # directory containing best_model.h5 + scaler_and_cols.pkl
# Fallback: some projects store multi models under `..._phase6E_multi` or similar. Adjust if needed.

# The processed parquet used for feature columns (must contain feature columns used at training)
PROCESSED_PARQUET_TEMPLATE = "datasets/processed/{SYMBOL}/processed_phase7S_single/{SYMBOL}_phase7S_single.parquet"
PROCESSED_PQ_FALLBACK = "datasets/processed/{SYMBOL}/processed_phase4/{SYMBOL}_phase4.parquet"

OUT_HTML_DIR = Path("predictions")
OUT_HTML_DIR.mkdir(exist_ok=True)

BINANCE_KLINES_API = "https://api.binance.com/api/v3/klines"

# If your regression targets are percent values: predicted_price = current_price * (1 + pct/100)
# If training used raw returns (ratio), set USE_PCT=True; if training used fractional returns (0.01 = 1%), adjust accordingly.
USE_PCT = True

# Which horizons to output from multi-model
MULTI_HORIZONS = ["6h", "12h", "24h"]
# HORIZON mapping to steps relative to your anchor timeframe:
# If your training used 15m anchor and target_horizon steps = horizon_hours*4, this is only informational.
# We only use the percent predictions directly.
# ---------------------------------------------------------------------------

# -------------------------- Helpers: custom objects -------------------------
# Common custom items observed in your training code — add more if needed.

class PositionalEncoding(layers.Layer):
    def __init__(self, seq_len=None, d_model=None, **kwargs):
        # accept unknown kwargs for deserialization compatibility
        super().__init__(**{k: v for k, v in kwargs.items() if k in ("trainable","dtype")})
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

def weighted_mse(weights):
    w = tf.constant(weights.reshape((1, -1)), dtype=tf.float32)
    def loss(y_true, y_pred):
        per = tf.math.squared_difference(y_true, y_pred)
        return tf.reduce_mean(per * w)
    return loss

def weighted_bce(weights):
    w = tf.constant(weights.reshape((1, -1)), dtype=tf.float32)
    def loss(y_true, y_pred):
        eps = 1e-7
        y_pred = tf.clip_by_value(y_pred, eps, 1. - eps)
        per = -(y_true * tf.math.log(y_pred) + (1-y_true) * tf.math.log(1-y_pred))
        return tf.reduce_mean(per * w)
    return loss

# Add more custom objects if your saved models used them (e.g. focal loss 'fl', Warmup schedulers, etc.)
CUSTOM_OBJECTS = {
    "PositionalEncoding": PositionalEncoding,
    "weighted_mse": weighted_mse(np.array([1.6,1.3,1.0,0.9],dtype=np.float32)),
    "weighted_bce": weighted_bce(np.array([1.6,1.3,1.0,0.9],dtype=np.float32)),
    # add "fl": my_focal_loss if you saved it under name 'fl'
}

# -------------------------- Utilities --------------------------------------
def load_scaler_and_cols(path):
    if not Path(path).exists():
        raise FileNotFoundError(f"scaler_and_cols not found: {path}")
    obj = joblib.load(path)
    # Expect obj to be dict like {"scaler": scaler, "feature_cols": [...], "seq_len": INT}
    scaler = obj.get("scaler")
    feature_cols = obj.get("feature_cols") or obj.get("feature_cols", None)
    seq_len = obj.get("seq_len", obj.get("seq_len", None))
    return scaler, feature_cols, seq_len

def fetch_current_price(symbol):
    # Binance ticker price endpoint (simple)
    r = requests.get(f"https://api.binance.com/api/v3/ticker/price", params={"symbol": symbol}, timeout=10)
    r.raise_for_status()
    return float(r.json()["price"])

def fetch_recent_klines(symbol, interval="15m", limit=200):
    params = {"symbol": symbol, "interval": interval, "limit": limit}
    r = requests.get(BINANCE_KLINES_API, params=params, timeout=10)
    r.raise_for_status()
    data = r.json()
    df = pd.DataFrame(data, columns=[
        "open_time","open","high","low","close","volume","close_time","quote_av","trades","tb_base_av","tb_quote_av","ignore"
    ])
    df["open"] = df["open"].astype(float)
    df["high"] = df["high"].astype(float)
    df["low"] = df["low"].astype(float)
    df["close"] = df["close"].astype(float)
    df["volume"] = df["volume"].astype(float)
    return df

def make_sequence_from_parquet(parquet_path, feature_cols, seq_len):
    # loads parquet (processed dataset), picks last seq_len rows of feature_cols
    df = pd.read_parquet(parquet_path)
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required feature columns in parquet: {missing[:8]}{'...' if len(missing)>8 else ''}")
    last = df[feature_cols].iloc[-seq_len:].astype(np.float32)
    if len(last) < seq_len:
        raise RuntimeError(f"Not enough rows in parquet to build sequence: found {len(last)}, need {seq_len}")
    return last.values  # shape (seq_len, n_features)

def build_prediction_price(curr_price, pred_pct):
    # pred_pct is percent, e.g. 1.5 => +1.5%
    if pred_pct is None:
        return None
    if USE_PCT:
        return float(curr_price * (1.0 + pred_pct/100.0))
    else:
        # if training target was fractional return like 0.015 => 1.5%, treat accordingly
        return float(curr_price * (1.0 + pred_pct))

# -------------------------- Main runner ------------------------------------
def run(symbol):
    SYMBOL = symbol.upper()
    print(f"=== Running live inference for {SYMBOL} ===")

    # Build model paths (try a couple of naming conventions)
    model_1h_dir = Path(MODEL_1H_DIR_TEMPLATE.format(SYMBOL=SYMBOL))
    model_multi_dir = Path(MODEL_MULTI_DIR_TEMPLATE.format(SYMBOL=SYMBOL))

    # load scaler_and_cols for 1h model (prefer the explicit scaler in that folder)
    scaler1_path = model_1h_dir / "scaler_and_cols.pkl"
    scaler_multi_path = model_multi_dir / "scaler_and_cols.pkl"
    # fallback: scaler in model_multi if missing
    if not scaler1_path.exists() and scaler_multi_path.exists():
        scaler1_path = scaler_multi_path

    if not scaler1_path.exists():
        raise FileNotFoundError(f"Cannot find scaler_and_cols.pkl for {SYMBOL} in {model_1h_dir} or {model_multi_dir}.")

    scaler, feature_cols, seq_len = load_scaler_and_cols(scaler1_path)
    print(f"Loaded scaler (expects {len(feature_cols)} features). seq_len={seq_len}")

    # Choose processed parquet to extract the same features
    pq_path = Path(PROCESSED_PARQUET_TEMPLATE.format(SYMBOL=SYMBOL))
    if not pq_path.exists():
        pq_path = Path(PROCESSED_PQ_FALLBACK.format(SYMBOL=SYMBOL))
    if not pq_path.exists():
        raise FileNotFoundError(f"Processed parquet not found for {SYMBOL}. Checked {pq_path}")

    # Build seq for prediction
    seq_array = make_sequence_from_parquet(pq_path, feature_cols, seq_len)  # shape (seq_len, n_features)
    X_in = scaler.transform(seq_array.astype(np.float32))  # shape (seq_len, n_features)
    X_batch = np.expand_dims(X_in, axis=0)  # (1, seq_len, n_features)
    print("Prepared input batch:", X_batch.shape)

    # load models with custom objects (robustly try a few names)
    best1 = model_1h_dir / "best_model.h5"
    if not best1.exists():
        # try .keras or other path
        best1 = model_1h_dir / "best_model.keras"
    if not best1.exists():
        raise FileNotFoundError(f"1h model not found in {model_1h_dir}")

    best_multi = model_multi_dir / "best_model.h5"
    if not best_multi.exists():
        best_multi = model_multi_dir / "best_model.keras"

    print("Loading 1h model:", best1)
    model_1h = keras.models.load_model(str(best1), custom_objects=CUSTOM_OBJECTS)

    # For multi model, we may need to supply custom losses mapping; attempt to load with our custom_objects
    print("Loading multi-horizon model:", best_multi)
    model_multi = keras.models.load_model(str(best_multi), custom_objects=CUSTOM_OBJECTS)

    # Get current price from Binance
    try:
        current_price = fetch_current_price(SYMBOL)
    except Exception as e:
        print("Warning: failed to fetch live price, using last close from parquet")
        df_check = pd.read_parquet(pq_path)
        current_price = float(df_check[feature_cols[0]].iloc[-1]) if len(df_check)>0 else 0.0

    print(f"Current price: {current_price:.6f}")

    # Predict 1h
    preds_1h = model_1h.predict(X_batch, verbose=0)
    # model outputs might be [reg, clf] or dict - handle both:
    if isinstance(preds_1h, list) or isinstance(preds_1h, tuple):
        pred_reg_1h = np.asarray(preds_1h[0]).flatten()[0]
        pred_clf_1h = np.asarray(preds_1h[1]).flatten()[0]
    else:
        # if model returned dict-like
        pred_reg_1h = np.asarray(preds_1h["regression"]).flatten()[0]
        pred_clf_1h = np.asarray(preds_1h["classification"]).flatten()[0]

    price_1h = build_prediction_price(current_price, pred_reg_1h)
    print(f"1h → pct: {pred_reg_1h:.6f}   dir_prob: {pred_clf_1h:.4f}   predicted_price: {price_1h:.6f}")

    # Predict multi horizon
    preds_multi = model_multi.predict(X_batch, verbose=0)
    # multi model expected outputs: regression (n_h) and classification (n_h) or possibly (reg_out, clf_out)
    if isinstance(preds_multi, (list, tuple)) and len(preds_multi) >= 2:
        # assume first is reg with shape (1,n), second is clf (1,n)
        reg = np.asarray(preds_multi[0]).reshape(-1)
        clf = np.asarray(preds_multi[1]).reshape(-1)
    elif isinstance(preds_multi, dict):
        reg = np.asarray(preds_multi.get("regression")).reshape(-1)
        clf = np.asarray(preds_multi.get("classification")).reshape(-1)
    else:
        raise RuntimeError("Unexpected model_multi output shape/type")

    # Map reg/clf to horizons order. We attempt to match counts.
    n_h = reg.shape[-1]
    mapping = {}
    # If model had 4 outputs originally (1h,6h,12h,24h), then we drop 1h
    # But user told multi model contains 6/12/24, so we assume reg length == len(MULTI_HORIZONS)
    if n_h == len(MULTI_HORIZONS):
        for i, h in enumerate(MULTI_HORIZONS):
            mapping[h] = {"pct": float(reg[i]), "prob": float(clf[i]), "price": build_prediction_price(current_price, float(reg[i]))}
    else:
        # If n_h==4 (1h as well), we skip index 0
        if n_h == 4:
            for i, h in enumerate(["1h"] + MULTI_HORIZONS):
                if h == "1h": continue
                idx = i
                mapping[h] = {"pct": float(reg[idx]), "prob": float(clf[idx]), "price": build_prediction_price(current_price, float(reg[idx]))}
        else:
            # best effort: assign sequential horizons
            for i in range(n_h):
                h = f"t{i}"
                mapping[h] = {"pct": float(reg[i]), "prob": float(clf[i]), "price": build_prediction_price(current_price, float(reg[i]))}

    # Print multi predictions
    print("\nMulti-horizon predictions:")
    for h in mapping:
        print(f"{h}: pct={mapping[h]['pct']:.6f}  prob={mapping[h]['prob']:.4f}  price={mapping[h]['price']:.6f}")

    # ---------------- Plotting (Plotly) ----------------
    # fetch recent klines (for live price feed)
    try:
        kl = fetch_recent_klines(SYMBOL, interval="15m", limit=96)  # 24h of 15m candles
        kl['time'] = pd.to_datetime(kl['open_time'], unit='ms')
        times = kl['time']
        closes = kl['close']
    except Exception as e:
        print("Failed to fetch klines for plotting:", e)
        times = pd.date_range(end=pd.Timestamp.now(), periods=24, freq='H')
        closes = np.linspace(current_price*0.99, current_price*1.01, len(times))

    # Build predicted timeline (now + horizons). We'll place 1h at +1, 6h +6 etc.
    now = pd.Timestamp.now()
    pred_points = []
    labels = []
    preds_prices = []
    # 1h from transformer:
    pred_points.append(now + pd.Timedelta(hours=1))
    labels.append("1h")
    preds_prices.append(price_1h)
    for h in MULTI_HORIZONS:
        pred_points.append(now + pd.Timedelta(hours=int(h.replace("h",""))))
        labels.append(h)
        preds_prices.append(mapping[h]["price"])

    # Plot interactive figure
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=times, y=closes, mode="lines", name=f"{SYMBOL} live close", line=dict(color="#ffffff")))
    # Predicted line: actual last price -> predicted points smoothing
    actual_last_time = times.iloc[-1] if len(times)>0 else now
    actual_last_price = closes.iloc[-1] if len(closes)>0 else current_price
    pred_x = [actual_last_time] + pred_points
    pred_y = [actual_last_price] + preds_prices
    fig.add_trace(go.Scatter(x=pred_x, y=pred_y, mode="lines+markers", name="AI prediction", line=dict(color="#00ccff")))
    for i, (t, p, lab) in enumerate(zip(pred_points, preds_prices, labels)):
        fig.add_trace(go.Scatter(x=[t], y=[p], mode="markers+text", text=[f"{lab}: {p:.2f}"], textposition="top center", marker=dict(size=10)))
    fig.update_layout(
        title=f"{SYMBOL} Live price + AI predictions",
        template="plotly_dark",
        xaxis_title="Time",
        yaxis_title="Price",
        legend=dict(bgcolor="rgba(0,0,0,0.3)")
    )

    out_file = OUT_HTML_DIR / f"{SYMBOL}_live_predictions.html"
    fig.write_html(str(out_file), include_plotlyjs="cdn")
    print("Saved interactive plot:", out_file)

    # Return results for programmatic use
    return {
        "symbol": SYMBOL,
        "current_price": current_price,
        "pred_1h": {"pct": float(pred_reg_1h), "prob": float(pred_clf_1h), "price": float(price_1h)},
        "multi": mapping,
        "out_html": str(out_file)
    }

# ----------------- CLI entrypoint -------------------
if __name__ == "__main__":
    # allow CLI arg SYMBOL or env var
    if len(sys.argv) >= 2:
        symbol = sys.argv[1]
    else:
        symbol = os.environ.get("SYMBOL", "ETHUSDT")
    res = run(symbol)
    print("\nDone.")
