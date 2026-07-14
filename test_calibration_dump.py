#!/usr/bin/env python3
"""
test_calibration_dump.py
-------------------------
Extracts probability predictions + true labels for Phase7S
so we can later do calibration analysis (ECE, reliability curves, etc).
"""

import os
from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow import keras

BASE_MODELS = Path("models")
BASE_VAL = Path("datasets/validation")
OUT_DIR = Path("calibration_dumps")
OUT_DIR.mkdir(exist_ok=True, parents=True)

COINS = [
    "ETHUSDT","BTCUSDT","BNBUSDT","ADAUSDT",
    "XRPUSDT","DOGEUSDT","SOLUSDT","DOTUSDT"
]

# ---------------------------------------------------------
# ✔ FIXED PositionalEncoding (compatible with all configs)
# ---------------------------------------------------------
class PositionalEncoding(keras.layers.Layer):
    def __init__(self, **kwargs):
        # Accept ANY arguments (seq_len, d_model, etc)
        self.seq_len = kwargs.pop("seq_len", None)
        self.d_model = kwargs.pop("d_model", None)
        super().__init__(**kwargs)

    def call(self, x):
        return x  # No-op

    def get_config(self):
        cfg = super().get_config()
        if self.seq_len is not None:
            cfg["seq_len"] = self.seq_len
        if self.d_model is not None:
            cfg["d_model"] = self.d_model
        return cfg


# ---------------------------------------------------------
# ✔ FIXED loader: supports BOTH names used in saved models
#   - "PositionalEncoding"
#   - "custom_layers>PositionalEncoding"  (BNBUSDT)
# ---------------------------------------------------------
def safe_load_model(path: Path):
    custom_objects = {
        "PositionalEncoding": PositionalEncoding,
        "custom_layers>PositionalEncoding": PositionalEncoding
    }

    with keras.utils.custom_object_scope(custom_objects):
        return keras.models.load_model(str(path), compile=False)


# ---------------------------------------------------------
# Main processing for each coin
# ---------------------------------------------------------
def process_coin(coin):
    print(f"\n=== {coin} ===")

    model_dir = BASE_MODELS / coin / f"{coin}_phase7S_transformer_1h_Final"
    model_file = model_dir / "best_model.h5"

    if not model_file.exists():
        print(f"  ❌ Model not found: {model_file}")
        return

    print("  Loading model...")
    model = safe_load_model(model_file)

    # load validation
    val_dir = BASE_VAL / coin / "phase7S"
    X_file = val_dir / "X_val.npy"
    y_file = val_dir / "y_val.npy"

    if not X_file.exists() or not y_file.exists():
        print(f"  ❌ Validation .npy files missing for {coin}")
        return

    print("  Loading validation...")
    X = np.load(X_file)
    y = np.load(y_file)

    # Model expects (N, seq_len, feats)
    print("  Predicting...")
    preds = model.predict(X, batch_size=256, verbose=0)

    # Transformer output: a single probability vector
    if isinstance(preds, (list, tuple)):
        preds = preds[0].reshape(-1)
    else:
        preds = preds.reshape(-1)

    # Save calibration dump
    out_file = OUT_DIR / f"{coin}_calibration_dump.npz"
    np.savez(out_file, probs=preds, labels=y)

    print(f"  ✔ Saved: {out_file}")


# ---------------------------------------------------------
# Run all coins
# ---------------------------------------------------------
def main():
    for c in COINS:
        try:
            process_coin(c)
        except Exception as e:
            print(f"  ❌ Error for {c}: {e}")


if __name__ == "__main__":
    main()
