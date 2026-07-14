# models/lstm_infer.py

import os
import sys
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt

from config import Config


def load_data(symbol, lookback=Config.LOOKBACK):
    """Load the dataset and return OHLCV normalized features + scaler."""
    file_path = os.path.join(Config.DATA_DIR, f"{symbol}.csv")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    df = pd.read_csv(file_path)
    if not all(col in df.columns for col in ["open", "high", "low", "close", "volume"]):
        raise ValueError(f"OHLCV columns not found in {file_path}")

    data = df[["open", "high", "low", "close", "volume"]].values
    from sklearn.preprocessing import MinMaxScaler
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(data)

    X, y = [], []
    for i in range(lookback, len(scaled)):
        X.append(scaled[i - lookback:i])
        y.append(scaled[i, 3])  # close column index = 3

    X, y = np.array(X), np.array(y)
    return X, y, scaler, df


def predict_next(symbol, horizon_name="24h"):
    """Load trained model and predict the next price."""
    model_path = os.path.join(Config.ARTIFACTS_DIR, symbol, f"lstm_{horizon_name}.h5")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Trained model not found: {model_path}")

    model = tf.keras.models.load_model(model_path)

    # Load data
    X, y, scaler, df = load_data(symbol)

    # Take last sequence
    last_seq = X[-1:]
    pred_scaled = model.predict(last_seq)
    # Inverse transform: only close column
    dummy = np.zeros((1, 5))
    dummy[0, 3] = pred_scaled[0, 0]
    inv = scaler.inverse_transform(dummy)
    predicted_close = inv[0, 3]

    print(f"📈 Next predicted close for {symbol} ({horizon_name}): {predicted_close:.2f}")


def evaluate_model(symbol, horizon_name="24h"):
    """Evaluate model performance on test set."""
    model_path = os.path.join(Config.ARTIFACTS_DIR, symbol, f"lstm_{horizon_name}.h5")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Trained model not found: {model_path}")

    model = tf.keras.models.load_model(model_path)

    X, y, scaler, df = load_data(symbol)

    # Predict on all sequences
    preds_scaled = model.predict(X)

    # Inverse transform
    dummy_preds = np.zeros((len(preds_scaled), 5))
    dummy_preds[:, 3] = preds_scaled[:, 0]
    preds = scaler.inverse_transform(dummy_preds)[:, 3]

    dummy_true = np.zeros((len(y), 5))
    dummy_true[:, 3] = y
    true = scaler.inverse_transform(dummy_true)[:, 3]

    # Compute metrics
    rmse = np.sqrt(mean_squared_error(true, preds))
    mae = mean_absolute_error(true, preds)
    r2 = r2_score(true, preds)
    accuracy = max(0.0, min(1.0, r2)) * 100  # Clamp between 0 and 100

    print(f"\n📊 Evaluation Results for {symbol} ({horizon_name})")
    print(f"   RMSE    : {rmse:.4f}")
    print(f"   MAE     : {mae:.4f}")
    print(f"   R²      : {r2:.4f}")
    print(f"   Accuracy: {accuracy:.2f}%")

    # Ensure plots directory exists
    plots_dir = os.path.join(Config.ARTIFACTS_DIR, symbol, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    # Plot results
    plt.figure(figsize=(12, 6))
    plt.plot(true[-200:], label="Actual")
    plt.plot(preds[-200:], label="Predicted")
    plt.title(f"{symbol} Prediction vs Actual ({horizon_name})")
    plt.xlabel("Time Steps")
    plt.ylabel("Close Price")
    plt.legend()
    plt.tight_layout()

    # Save plot
    plot_path = os.path.join(plots_dir, f"{symbol}_{horizon_name}.png")
    plt.savefig(plot_path)
    plt.close()

    print(f"📂 Plot saved to {plot_path}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage:")
        print("  python -m models.lstm_infer SYMBOL eval [HORIZON_NAME]")
        print("  python -m models.lstm_infer SYMBOL HORIZON_NAME")
        sys.exit(1)

    symbol = sys.argv[1]
    mode = sys.argv[2]

    if mode == "eval":
        # If user provides horizon, evaluate only that one
        if len(sys.argv) == 4:
            horizon = sys.argv[3]
            evaluate_model(symbol, horizon)
        else:
            # Otherwise, evaluate all horizons
            for horizon in Config.HORIZONS.keys():
                evaluate_model(symbol, horizon)
    else:
        # Prediction mode
        horizon = mode
        predict_next(symbol, horizon)
