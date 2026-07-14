# inference/infer_TEMPLATE.py
import requests
import numpy as np
import pandas as pd
import tensorflow as tf
import joblib
import matplotlib.pyplot as plt
from pathlib import Path
import time

###############################################################################
# CONFIG
###############################################################################
SYMBOL = "BTCUSDT"       # change per file: BTCUSDT, ETHUSDT, BNBUSDT, etc.
BASE = SYMBOL.replace("USDT", "")
MODEL_1H = Path(f"models/{SYMBOL}/{SYMBOL}_phase7S_transformer_1h_Final/best_model.h5")
MODEL_MULTI = Path(f"models/{SYMBOL}/{SYMBOL}_phase6E/best_model.h5")
SCALER_1H = Path(f"models/{SYMBOL}/{SYMBOL}_phase7S_transformer_1h_Final/scaler_and_cols.pkl")
SCALER_MULTI = Path(f"models/{SYMBOL}/{SYMBOL}_phase6E/scaler_and_cols.pkl")

PLOT_DIR = Path(f"plots/{BASE}")
PLOT_DIR.mkdir(parents=True, exist_ok=True)

###############################################################################
# FETCH REALTIME PRICE (BINANCE)
###############################################################################
def get_price():
    url = f"https://api.binance.com/api/v3/ticker/price?symbol={SYMBOL}"
    data = requests.get(url).json()
    return float(data["price"])

###############################################################################
# FETCH RECENT OHLCV (NEEDED FOR LAST FEATURE ROW)
###############################################################################
def get_recent_ohlcv(minutes=120):
    url = f"https://api.binance.com/api/v3/klines?symbol={SYMBOL}&interval=1m&limit={minutes}"
    data = requests.get(url).json()

    df = pd.DataFrame([
        [
            float(x[1]), float(x[2]), float(x[3]), float(x[4]),
            float(x[5])
        ]
        for x in data
    ], columns=["open", "high", "low", "close", "volume"])

    return df

###############################################################################
# PREP INPUT VECTORS FOR MODELS
###############################################################################
def prepare_input(df, scaler_dict):
    cols = scaler_dict["feature_cols"]
    seq_len = scaler_dict.get("seq_len", 1)

    # create missing columns if needed
    for c in cols:
        if c not in df.columns:
            df[c] = 0.0

    X = df[cols].values.astype(np.float32)
    X_scaled = scaler_dict["scaler"].transform(X)

    if seq_len > 1:
        return X_scaled[-seq_len:].reshape(1, seq_len, -1)
    else:
        return X_scaled[-1:].reshape(1, -1)

###############################################################################
# PREDICT FUTURE PRICES
###############################################################################
def run_inference():
    print(f"\n=== Running inference for {SYMBOL} ===")

    # Load scalers
    sc1h = joblib.load(SCALER_1H)
    scM  = joblib.load(SCALER_MULTI)

    # Load models
    m1h = tf.keras.models.load_model(str(MODEL_1H), compile=False)
    mM  = tf.keras.models.load_model(str(MODEL_MULTI), compile=False)

    # Fetch last OHLCV
    df = get_recent_ohlcv()

    # Build synthetic feature row (simple version)
    df["return_1m"] = df["close"].pct_change().fillna(0)
    df["vol_change"] = df["volume"].pct_change().fillna(0)

    # Prepare inputs
    X1h = prepare_input(df, sc1h)
    Xmulti = prepare_input(df, scM)

    # Predictions
    pred_1h = m1h.predict(X1h)[0][0]
    pred_multi = mM.predict(Xmulti)

    reg = pred_multi[0][0]
    true_price = get_price()

    future_prices = {
        "1h": true_price * (1 + reg[0]),
        "6h": true_price * (1 + reg[1]),
        "12h": true_price * (1 + reg[2]),
        "24h": true_price * (1 + reg[3]),
    }

    print("\nCurrent Price:", true_price)
    print("\nPredicted Prices:")
    for h, p in future_prices.items():
        print(f"  {h}: {p:.4f}")

    # Plot
    save_plot(df["close"].values, future_prices)

###############################################################################
# SAVE PLOT
###############################################################################
def save_plot(history, future):
    plt.figure(figsize=(10,5))
    plt.plot(history[-60:], label="Recent Market Price")
    for h, price in future.items():
        plt.scatter(len(history), price, label=f"{h} prediction")

    plt.legend()
    plt.title("Crypto Prediction")
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "prediction.png")
    plt.close()

###############################################################################
# MAIN
###############################################################################
if __name__ == "__main__":
    run_inference()
