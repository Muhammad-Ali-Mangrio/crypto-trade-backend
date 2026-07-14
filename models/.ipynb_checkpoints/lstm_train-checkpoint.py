# models/lstm_train.py

import os
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.regularizers import l2
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.preprocessing import MinMaxScaler

from config import Config


# -----------------------------
# Data Loader
# -----------------------------
def load_data(symbol, horizon_hours, lookback=Config.LOOKBACK):
    file_path = os.path.join(Config.DATA_DIR, f"{symbol}.csv")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    df = pd.read_csv(file_path)

    # Required features: OHLCV
    required_cols = ["open", "high", "low", "close", "volume"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"'{col}' column not found in {file_path}")

    # Scale all features together
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled = scaler.fit_transform(df[required_cols].values)

    X, y = [], []
    for i in range(lookback, len(scaled) - horizon_hours):
        X.append(scaled[i - lookback:i, :])       # All 5 features
        y.append(scaled[i + horizon_hours, 3])    # Predict "close" (index 3)

    X, y = np.array(X), np.array(y)
    return X, y, scaler


# -----------------------------
# LSTM Model
# -----------------------------
def build_model(lookback, n_features, dropout, l2_reg):
    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=(lookback, n_features), kernel_regularizer=l2(l2_reg)),
        Dropout(dropout),
        LSTM(32, kernel_regularizer=l2(l2_reg)),
        Dropout(dropout),
        Dense(1)
    ])
    model.compile(optimizer="adam", loss="mse")
    return model


# -----------------------------
# Training Function
# -----------------------------
def train_symbol(symbol):
    print(f"\n🔹 Training for {symbol}...")

    for horizon_name, horizon_hours in Config.HORIZONS.items():
        print(f"  ➡ Horizon: {horizon_name} ({horizon_hours} hours ahead)")

        # Load dataset
        X, y, scaler = load_data(symbol, int(horizon_hours))
        n_features = X.shape[2]

        # Build model
        model = build_model(Config.LOOKBACK, n_features, Config.DROPOUT, Config.L2_REG)

        # Early stopping
        es = EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)

        # Train
        history = model.fit(
            X, y,
            epochs=Config.EPOCHS,
            batch_size=Config.BATCH_SIZE,
            validation_split=Config.VALIDATION_SPLIT,
            callbacks=[es],
            verbose=2   # Only epoch-level logging
        )

        # Save model + scaler
        save_dir = os.path.join(Config.ARTIFACTS_DIR, symbol)
        os.makedirs(save_dir, exist_ok=True)

        model.save(os.path.join(save_dir, f"lstm_{horizon_name}.h5"))
        np.save(os.path.join(save_dir, f"scaler_{horizon_name}.npy"), scaler.scale_)   # Save scaler params
        np.save(os.path.join(save_dir, f"min_{horizon_name}.npy"), scaler.min_)

        print(f"✅ Saved {symbol} model + scaler for {horizon_name} horizon.")


# -----------------------------
# Main Script
# -----------------------------
if __name__ == "__main__":
    os.makedirs(Config.ARTIFACTS_DIR, exist_ok=True)
    for sym in Config.SYMBOLS:
        train_symbol(sym)  
