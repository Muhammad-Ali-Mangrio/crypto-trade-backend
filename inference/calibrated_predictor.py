# inference/calibrated_predictor.py

import numpy as np
import pickle
from tensorflow import keras

CALIB_DIR = "calibration_models"

def load_calibrator(coin="ETHUSDT"):
    """Load isotonic regression calibrator (.pkl)."""
    path = f"{CALIB_DIR}/{coin}_iso.pkl"
    with open(path, "rb") as f:
        return pickle.load(f)

def load_model(model_path):
    """Load trained Keras classifier/regression model."""
    return keras.models.load_model(model_path, compile=False)

def calibrated_probability(raw_prob, calibrator):
    """Clip → calibrate → return true calibrated probability."""
    raw_prob = float(raw_prob)
    raw_prob = np.clip(raw_prob, 0.0, 1.0)
    return float(calibrator.predict([raw_prob])[0])

def apply_calibration(raw_probs_dict, coin):
    """Apply isotonic calibrator on all horizons."""
    calibrator = load_calibrator(coin)
    calibrated = {}
    for horizon, raw in raw_probs_dict.items():
        calibrated[horizon] = calibrated_probability(raw, calibrator)
    return calibrated
