# data/lstm_infer_btc_phase7_stage1_confboost.py
"""
Inference for Stage-1 (1h) model with temperature scaling and live Binance price.

 - Loads model from models/BTCUSDT_phase7_stage1_confboost/best_model.h5
 - Loads meta (scaler, feature_cols, seq_len) from meta.pkl
 - Prepares last sequence using dataset parquet (same source used for training)
 - Queries Binance public API for current BTCUSDT price
 - Predicts % change and classification prob, applies temperature scaling to classification
 - Prints: current price, per-horizon (1h) predicted pct, estimated price, direction, confidence%
Usage:
    python -m data.lstm_infer_btc_phase7_stage1_confboost
"""
import joblib
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from binance.client import Client
from datetime import datetime

# Config
MODEL_DIR = Path("models/BTCUSDT_phase7_stage1_confboost")
MODEL_PATH = MODEL_DIR / "best_model.h5"
META_PATH = MODEL_DIR / "meta.pkl"
# default data location (same as training)
DATA_FILE = Path("datasets/processed_phase6E/BTCUSDT_phase6E.parquet")

TEMPERATURE = 0.7  # default; overridden by meta if present

def load_model_and_meta():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}. Train first.")
    if not META_PATH.exists():
        raise FileNotFoundError(f"Meta not found: {META_PATH}. Train first.")
    model = tf.keras.models.load_model(str(MODEL_PATH), compile=False)
    meta = joblib.load(META_PATH)
    return model, meta

def prepare_input_from_data(meta, data_file=DATA_FILE):
    seq_len = int(meta.get("seq_len", 32))
    feature_cols = meta["feature_cols"]
    scaler = meta["scaler"]

    df = pd.read_parquet(data_file)
    # ensure short-term features exist
    # If missing, compute minimal ones (1h_rsi, volatility etc.) — same logic as trainer
    if "1h_close" not in df.columns:
        raise RuntimeError("data file missing 1h_close column.")
    # compute same derived features if absent to ensure feature_cols present
    if "1h_volatility" not in df.columns:
        df["1h_close_pct_1"] = df["1h_close"].pct_change(1).fillna(0)
        df["1h_volatility"] = df["1h_close_pct_1"].rolling(window=8, min_periods=1).std().fillna(0)
    if "1h_rsi" not in df.columns:
        try:
            import ta
            df["1h_rsi"] = ta.momentum.RSIIndicator(df["1h_close"], window=14).rsi().fillna(50)
        except Exception:
            delta = df["1h_close"].diff().fillna(0)
            up = delta.clip(lower=0).rolling(14).mean()
            down = -delta.clip(upper=0).rolling(14).mean()
            rs = up / (down + 1e-8)
            df["1h_rsi"] = (100 - (100 / (1 + rs))).fillna(50)
    if "1h_ema_fast" not in df.columns:
        df["1h_ema_fast"] = df["1h_close"].ewm(span=8, adjust=False).mean()
    if "1h_ema_slow" not in df.columns:
        df["1h_ema_slow"] = df["1h_close"].ewm(span=21, adjust=False).mean()
    if "1h_ema_cross" not in df.columns:
        df["1h_ema_cross"] = (df["1h_ema_fast"] > df["1h_ema_slow"]).astype(int)

    # select feature cols (if some are missing, fill zeros)
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        # warn but continue by adding zeros
        print("⚠️ Missing features in dataset for inference:", missing)
        for c in missing:
            df[c] = 0.0

    feat_df = df[feature_cols].astype(float)
    X_all = feat_df.values
    X_scaled = scaler.transform(X_all).astype(np.float32)

    if len(X_scaled) < seq_len:
        raise RuntimeError(f"Not enough rows ({len(X_scaled)}) to form seq_len {seq_len}")

    X_input = X_scaled[-seq_len:].reshape(1, seq_len, X_scaled.shape[1])
    return X_input, df

def get_binance_price(symbol="BTCUSDT"):
    client = Client()  # public
    tick = client.get_symbol_ticker(symbol=symbol)
    return float(tick["price"])

def temp_scale_probs(p_array, T):
    """
    p_array: numpy array of probabilities in (0,1)
    T: temperature <1 to sharpen, >1 to soften
    Performs: logit = log(p/(1-p)); scaled = sigmoid(logit / T)
    Handles p=0/1 numerically by clipping.
    """
    eps = 1e-8
    p = np.clip(p_array, eps, 1 - eps)
    logit = np.log(p / (1 - p))
    scaled = 1.0 / (1.0 + np.exp(- logit / float(T)))
    return scaled

def infer():
    model, meta = load_model_and_meta()
    seq_len = int(meta.get("seq_len", SEQ_LEN))
    temp = float(meta.get("temperature", TEMPERATURE))
    X_input, df = prepare_input_from_data(meta)

    # predict
    preds = model.predict(X_input, verbose=0)
    pred_pct = preds[0].reshape(-1)[0]  # regression % (e.g. +0.5 means +0.5%)
    pred_prob_raw = preds[1].reshape(-1)[0]  # probability from model sigmoid

    # apply temperature scaling to classification probability
    pred_prob_cal = float(temp_scale_probs(np.array([pred_prob_raw]), temp)[0])

    # current Binance price
    try:
        curr = get_binance_price("BTCUSDT")
    except Exception:
        # fallback to last anchor price in dataset
        print("⚠️ Binance query failed; falling back to last dataset price (15m_close if present).")
        if "15m_close" in df.columns:
            curr = float(df["15m_close"].iloc[-1])
        else:
            curr = float(df["1h_close"].iloc[-1])

    now = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
    est_price = curr * (1.0 + pred_pct / 100.0)
    direction = "UP" if pred_prob_cal >= 0.5 else "DOWN"
    confidence = abs(pred_prob_cal - 0.5) * 2.0 * 100.0  # map [0.5..1] to [0..100]

    print("\n📈 BTCUSDT — 1h hybrid (Stage-1) inference")
    print(f"⏰ {now}")
    print(f"💰 Current Binance price: {curr:,.2f}")
    print("")
    print(f"→ 1h: {direction} | Δ% = {pred_pct:+.4f}% | est = {est_price:,.2f} | conf = {confidence:.1f}% (calibrated)")
    print("")
    print("ℹ️ Note: calibration temp =", temp)
    print("\n✅ Done.\n")

if __name__ == "__main__":
    infer()
