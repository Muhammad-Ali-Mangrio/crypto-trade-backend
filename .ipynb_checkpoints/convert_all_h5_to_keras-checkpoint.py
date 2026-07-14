"""
Convert ALL .h5 models to .keras (supports your PositionalEncoding and weights-only checkpoints)

Place this in your project root (same level as 'models/' and 'data/').
Run:
    python convert_all_h5_to_keras_with_transformers.py
"""

import os
from pathlib import Path
import tensorflow as tf
from datetime import datetime
import importlib.util
import sys
import joblib
import traceback

MODELS_ROOT = Path("models")
LOG_FILE = Path("convert_h5_to_keras_log.txt")

def log(msg: str):
    print(msg)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(msg + "\n")

# ------------------------------------------------------------------
# Your PositionalEncoding exact implementation (copied from your train script)
# ------------------------------------------------------------------
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np

class PositionalEncoding(layers.Layer):
    def __init__(self, seq_len=None, d_model=None, **kwargs):
        super().__init__(**kwargs)
        self.seq_len = seq_len
        self.d_model = d_model

    def build(self, input_shape):
        seq_len = self.seq_len or input_shape[1]
        d_model = self.d_model or input_shape[2]
        positions = np.arange(seq_len)[:, np.newaxis]
        dims = np.arange(d_model)[np.newaxis, :]
        angles = 1 / np.power(10000, (2 * (dims // 2)) / d_model)
        angle_rads = positions * angles
        angle_rads[:, 0::2] = np.sin(angle_rads[:, 0::2])
        angle_rads[:, 1::2] = np.cos(angle_rads[:, 1::2])
        self.pos_encoding = tf.constant(angle_rads[np.newaxis, ...], dtype=tf.float32)

    def call(self, x):
        return x + self.pos_encoding[:, :tf.shape(x)[1], :]

# register custom objects
CUSTOM_OBJECTS = {
    "PositionalEncoding": PositionalEncoding
}

# ------------------------------------------------------------------
# Helpers to attempt model reconstruction if file is weights-only
# ------------------------------------------------------------------
def find_scaler_meta(model_dir: Path):
    # look in model_dir and its parents for scaler_and_cols.pkl
    for p in [model_dir, *model_dir.parents]:
        candidate = p / "scaler_and_cols.pkl"
        if candidate.exists():
            try:
                meta = joblib.load(candidate)
                return candidate, meta
            except Exception:
                continue
    return None, None

def find_training_script_for_symbol(symbol: str):
    """
    Search data/<SYMBOL>/ for train_*phase7S_transformer*.py or similar training script.
    Returns Path or None.
    """
    data_dir = Path("data") / symbol
    if data_dir.exists() and data_dir.is_dir():
        for p in data_dir.glob("train*phase7S*transformer*.py"):
            return p
        # try any train_*.py
        for p in data_dir.glob("train_*.py"):
            text = p.read_text(errors="ignore")
            if "PositionalEncoding" in text or "phase7S" in text:
                return p
    # fallback: scan entire data/ for scripts that mention phase7S_transformer
    for p in Path("data").rglob("train*phase7S*transformer*.py"):
        return p
    return None

def import_module_from_path(path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)  # executes the module
        return mod
    except Exception as e:
        log(f"   ⚠ Error importing {path}: {e}")
        return None

def try_reconstruct_and_save(h5_path: Path):
    """
    Attempt to reconstruct a model architecture (for weights-only .h5 files),
    load weights, and save as .keras.
    """
    model_dir = h5_path.parent
    # extract symbol from path, e.g., models/BNBUSDT/...
    symbol = None
    parts = h5_path.parts
    # naive find symbol in path
    for p in parts:
        if p.upper().endswith("USDT") or p.upper().endswith("BTC") or p.upper().endswith("ETH"):
            # heuristic: folder like BNBUSDT
            symbol = p
            break
    if symbol is None:
        # fallback to parent folder name
        symbol = model_dir.name

    log(f"   Attempting reconstruction for weights-only model (symbol={symbol})")

    # find scaler_and_cols.pkl
    meta_path, meta = find_scaler_meta(model_dir)
    if meta is None:
        log("   ❌ scaler_and_cols.pkl not found — cannot determine seq_len/n_features reliably.")
        return False

    seq_len = None
    n_features = None
    if isinstance(meta, dict):
        seq_len = int(meta.get("seq_len") or meta.get("seq_len", 0) or 1)
        feature_cols = meta.get("feature_cols") or meta.get("feature_cols", [])
        if feature_cols:
            n_features = len(feature_cols)
    # fallback: try detect shape from memmap files if available
    if n_features is None:
        # look for memmap in same folder
        for fname in ["tmp_Xs.dat", "tmp_Xs.npy", "tmp_Xs.npz"]:
            candidate = model_dir / fname
            if candidate.exists():
                # can't easily read shape; skip
                pass

    log(f"   Found meta: seq_len={seq_len}, n_features={n_features}, meta_file={meta_path}")

    # find training script
    train_script = find_training_script_for_symbol(symbol)
    if train_script is None:
        log("   ❌ Training script for transformer not found under data/. Cannot reconstruct architecture.")
        return False

    log(f"   Found training script: {train_script}")

    mod = import_module_from_path(train_script, f"train_{symbol}_phase7S")
    if mod is None:
        log("   ❌ Failed to import training script.")
        return False

    # locate build_model function
    build_fn = None
    for name in ("build_model", "build_transformer_model", "build_model_transformer"):
        if hasattr(mod, name):
            build_fn = getattr(mod, name)
            break
    if build_fn is None and hasattr(mod, "build_model"):
        build_fn = getattr(mod, "build_model")

    if build_fn is None:
        # maybe the script name uses 'build_model' but nested - try to eval
        log("   ❌ build_model function not found in training script.")
        return False

    # call build_fn with expected args (n_features, seq_len) or (seq_len,n_features)
    model = None
    try:
        if n_features is not None and seq_len is not None:
            try:
                model = build_fn(n_features, seq_len)
            except TypeError:
                try:
                    model = build_fn(seq_len, n_features)
                except Exception as e:
                    log(f"   ⚠ build_fn call failed with both signatures: {e}")
                    model = None
        else:
            # try calling without args
            model = build_fn()
    except Exception as e:
        log(f"   ⚠ Error when calling build_fn: {e}")
        model = None

    if model is None:
        log("   ❌ Could not construct model instance from training script.")
        return False

    # load weights (weights-only .h5 expected)
    try:
        model.load_weights(str(h5_path))
    except Exception as e:
        log(f"   ❌ Failed to load weights into constructed model: {e}")
        # print traceback for debugging
        tb = traceback.format_exc()
        log(tb)
        return False

    # save full model
    keras_path = h5_path.with_suffix(".keras")
    try:
        model.save(keras_path)
        log(f"   ✅ Reconstructed & saved: {keras_path}")
        return True
    except Exception as e:
        log(f"   ❌ Failed to save reconstructed model: {e}")
        return False

# ------------------------------------------------------------------
# Main conversion loop
# ------------------------------------------------------------------
def convert_one(h5_file: Path):
    log(f"\n🔄 Converting: {h5_file}")
    # First attempt: try to load with custom_objects (handles normal saved models)
    try:
        model = tf.keras.models.load_model(h5_file, custom_objects=CUSTOM_OBJECTS, compile=False)
        keras_path = h5_file.with_suffix(".keras")
        model.save(keras_path)
        log(f"✅ Saved new format: {keras_path}")
        return True
    except Exception as e:
        err = str(e)
        log(f"   ⚠ Initial load failed: {err}")
        # if it's unknown custom object not PositionalEncoding, try loading w/o custom objects but that likely fails
        # if it's 'No model config found' attempt reconstruction using weights-only path
        if "No model config found" in err or "weights-only" in err or "Unable to find" in err:
            log("   Detected weights-only H5 (no config). Attempting reconstruction using training script and scaler metadata...")
            return try_reconstruct_and_save(h5_file)
        elif "Unknown layer" in err and "PositionalEncoding" in err:
            # maybe the config expects kwargs; ensure CUSTOM_OBJECTS contains PositionalEncoding (it does)
            # try again with CUSTOM_OBJECTS
            try:
                model = tf.keras.models.load_model(h5_file, custom_objects=CUSTOM_OBJECTS, compile=False)
                keras_path = h5_file.with_suffix(".keras")
                model.save(keras_path)
                log(f"✅ Saved new format: {keras_path}")
                return True
            except Exception as e2:
                log(f"   Retry with custom_objects failed: {e2}")
                # if still fails, attempt reconstruction
                return try_reconstruct_and_save(h5_file)
        else:
            # final attempt: try loading with custom_objects anyway
            try:
                model = tf.keras.models.load_model(h5_file, custom_objects=CUSTOM_OBJECTS, compile=False)
                keras_path = h5_file.with_suffix(".keras")
                model.save(keras_path)
                log(f"✅ Saved new format: {keras_path}")
                return True
            except Exception as e3:
                log(f"   Final load attempt failed: {e3}")
                # if final attempt fails and message indicates no config, try reconstruction
                if "No model config found" in str(e3):
                    return try_reconstruct_and_save(h5_file)
                return False

def main():
    if LOG_FILE.exists():
        LOG_FILE.unlink()
    log(f"===== H5 → KERAS Conversion Started ({datetime.now()}) =====")
    log(f"Scanning directory: {MODELS_ROOT}\n")

    total = success = failed = 0
    for h5_file in MODELS_ROOT.rglob("*.h5"):
        total += 1
        ok = convert_one(h5_file)
        if ok:
            success += 1
        else:
            failed += 1

    log("\n===== SUMMARY =====")
    log(f"Total models found: {total}")
    log(f"Successfully converted: {success}")
    log(f"Failed conversions: {failed}")
    log(f"\nLog saved to: {LOG_FILE}")
    log("===== DONE =====")

if __name__ == "__main__":
    main()
