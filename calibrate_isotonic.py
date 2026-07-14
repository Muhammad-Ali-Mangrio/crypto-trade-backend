#!/usr/bin/env python3
"""
calibrate_isotonic.py
Calibrates model probabilities using isotonic regression.

Expects calibration dumps like:
    calibration_dumps/<COIN>_calibration_dump.npz
containing exactly:
    probs  -> model output probabilities
    labels -> true 0/1 labels

Saves:
    calibration_models/<COIN>_iso.pkl
"""

import numpy as np
from pathlib import Path
import joblib
from sklearn.isotonic import IsotonicRegression

COINS = [
    "ETHUSDT","BTCUSDT","BNBUSDT","ADAUSDT",
    "XRPUSDT","DOGEUSDT","SOLUSDT","DOTUSDT"
]

DUMPS_DIR = Path("calibration_dumps")
OUT_DIR = Path("calibration_models")
OUT_DIR.mkdir(exist_ok=True, parents=True)

def train_coin(coin):
    print(f"\n--- {coin} ---")
    dump_file = DUMPS_DIR / f"{coin}_calibration_dump.npz"

    if not dump_file.exists():
        print(f"❌ Missing dump: {dump_file}")
        return False

    npz = np.load(dump_file)

    # REQUIRED keys
    if "probs" not in npz or "labels" not in npz:
        print(f"❌ Dump for {coin} missing keys. Found keys: {list(npz.keys())}")
        return False

    probs = npz["probs"].astype(float).ravel()
    labels = npz["labels"].astype(int).ravel()

    # Remove NaNs
    mask = ~np.isnan(probs)
    probs = probs[mask]
    labels = labels[mask]

    if len(probs) < 50:
        print(f"❌ Not enough samples for {coin}: {len(probs)}")
        return False

    # Fit isotonic
    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(probs, labels)

    # Save
    out_path = OUT_DIR / f"{coin}_iso.pkl"
    joblib.dump(iso, out_path)

    # Optional Brier comparison
    calibrated = iso.predict(probs)
    b_before = np.mean((probs - labels)**2)
    b_after  = np.mean((calibrated - labels)**2)

    print(f"   Samples: {len(probs)}")
    print(f"   Brier before: {b_before:.6f}")
    print(f"   Brier after:  {b_after:.6f}")
    print(f"   ✔ Saved calibrator: {out_path}")

    return True

def main():
    count = 0
    for coin in COINS:
        if train_coin(coin):
            count += 1
    print(f"\nDone: {count}/{len(COINS)} coins calibrated.")
    print(f"Saved to folder: {OUT_DIR}")

if __name__ == "__main__":
    main()
