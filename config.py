import os
import numpy as np
import random
import tensorflow as tf

class Config:
    # -----------------------------
    # Symbols for training/prediction
    # -----------------------------
    SYMBOLS = [
        "BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT",
        "DOGEUSDT", "XRPUSDT", "ADAUSDT", "DOTUSDT"
    ]

    # -----------------------------
    # Base candle interval and sequence
    # -----------------------------
    INTERVAL = "1h"        # Base interval for all calculations
    LOOKBACK = 60          # Last 60 candles (sequence length)

    # -----------------------------
    # Multi-horizon steps (relative to 1h candles)
    # -----------------------------
    HORIZONS = {
        "15m": 0.25,       # 15 minutes = 0.25 of 1h
        "1h": 1,           # 1 hour
        "24h": 24,         # 24 hours
        "7d": 24 * 7       # 7 days
    }

    # -----------------------------
    # Model / training hyperparameters
    # -----------------------------
    BATCH_SIZE = 32
    EPOCHS = 60
    VALIDATION_SPLIT = 0.1
    DROPOUT = 0.2
    L2_REG = 1e-4

    # -----------------------------
    # Paths
    # -----------------------------
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_DIR = os.path.join(BASE_DIR, "datasets")
    ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")

    # -----------------------------
    # Binance API
    # -----------------------------
    BINANCE_BASE = "https://api.binance.com"

    # -----------------------------
    # Random seed for reproducibility
    # -----------------------------
    SEED = 42


# ============================
# Initialize dirs + seed
# ============================
os.makedirs(Config.DATA_DIR, exist_ok=True)
os.makedirs(Config.ARTIFACTS_DIR, exist_ok=True)

np.random.seed(Config.SEED)
random.seed(Config.SEED)
tf.random.set_seed(Config.SEED)
