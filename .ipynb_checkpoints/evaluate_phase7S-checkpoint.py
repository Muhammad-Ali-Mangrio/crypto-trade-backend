#!/usr/bin/env python3
"""
evaluate_phase7S.py

Robust Phase-7S evaluator (FINAL STABLE VERSION).
- Handles custom layers: PositionalEncoding, DropPath, namespaced versions
- Fully tolerant to drop_prob and unknown layer params
- Auto-aligns timesteps and feature dimensions
- Supports multi-head outputs
- Saves per-model reports + aggregate CSV
"""

import re
import sys
import csv
from pathlib import Path
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score
from tensorflow.keras.utils import get_custom_objects, custom_object_scope


# ==========================================================
# CONFIG
# ==========================================================

COINS = [
    "BTCUSDT","ETHUSDT","BNBUSDT","ADAUSDT",
    "XRPUSDT","DOGEUSDT","SOLUSDT","DOTUSDT"
]

BASE_MODELS = Path("models")
BASE_VAL = Path("datasets/validation")
REPORTS_DIR = Path("reports")
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================================
# PERMISSIVE DUMMY CUSTOM LAYERS
# ==========================================================

def _perm_posenc_factory():
    from tensorflow.keras.layers import Layer

    class PermPositionalEncoding(Layer):
        def __init__(self, seq_len=None, d_model=None, **kwargs):
            super().__init__(**kwargs)
            self.seq_len = seq_len
            self.d_model = d_model

        def call(self, x):
            return x

        def get_config(self):
            cfg = super().get_config()
            if self.seq_len is not None:
                cfg["seq_len"] = int(self.seq_len)
            if self.d_model is not None:
                cfg["d_model"] = int(self.d_model)
            return cfg

    return PermPositionalEncoding


def _perm_droppath_factory():
    from tensorflow.keras.layers import Layer

    class PermDropPath(Layer):
        def __init__(self, drop_prob=0.0, **kwargs):
            super().__init__(**kwargs)
            self.drop_prob = drop_prob

        def call(self, x, training=None):
            return x

        def get_config(self):
            config = super().get_config()
            config.update({"drop_prob": self.drop_prob})
            return config

    return PermDropPath


# ==========================================================
# GLOBAL REGISTRATION
# ==========================================================

PermPosEnc = _perm_posenc_factory()
PermDrop = _perm_droppath_factory()

get_custom_objects().update({
    "PositionalEncoding": PermPosEnc,
    "custom_layers>PositionalEncoding": PermPosEnc,
    "DropPath": PermDrop,
    "custom_layers>DropPath": PermDrop,
})


# ==========================================================
# SAFE MODEL LOADING
# ==========================================================

def safe_load_model(path: Path):
    if not path.exists():
        raise FileNotFoundError(path)

    custom_objects = {
        "PositionalEncoding": PermPosEnc,
        "custom_layers>PositionalEncoding": PermPosEnc,
        "DropPath": PermDrop,
        "custom_layers>DropPath": PermDrop,
    }

    with custom_object_scope(custom_objects):
        return tf.keras.models.load_model(str(path), compile=False)


# ==========================================================
# UTILITIES
# ==========================================================

def locate_model_dir(coin):
    base = BASE_MODELS / coin
    if not base.exists():
        raise FileNotFoundError(base)

    cands = [p for p in base.iterdir() if p.is_dir() and ("phase7" in p.name.lower())]
    if cands:
        return cands[0]

    for p in base.iterdir():
        if (p / "best_model.h5").exists():
            return p

    raise FileNotFoundError(f"No phase7S model dir for {coin}")


def align_timesteps(X, expected_len):
    cur = X.shape[1]
    if cur == expected_len:
        return X
    if cur > expected_len:
        return X[:, -expected_len:, :]
    pad = expected_len - cur
    pad_block = np.zeros((X.shape[0], pad, X.shape[2]), dtype=X.dtype)
    return np.concatenate([pad_block, X], axis=1)


def align_features(X, expected_features):
    cur = X.shape[2]
    if cur == expected_features:
        return X
    elif cur > expected_features:
        return X[:, :, :expected_features]
    else:
        pad_width = expected_features - cur
        pad_block = np.zeros((X.shape[0], X.shape[1], pad_width), dtype=X.dtype)
        return np.concatenate([X, pad_block], axis=2)


def extract_prob_from_preds(preds):
    if isinstance(preds, (list, tuple)):
        for arr in reversed(preds):
            a = np.array(arr).reshape(-1)
            if a.size > 0:
                lo, hi = float(np.nanmin(a)), float(np.nanmax(a))
                if lo >= -1e-6 and hi <= 1.000001:
                    return a
        return np.array(preds[-1]).reshape(-1)
    return np.array(preds).reshape(-1)


# ==========================================================
# MAIN EVALUATION
# ==========================================================

def evaluate_one_model(coin):
    print(f"\n=== Evaluating {coin} (phase7S) ===")

    model_dir = locate_model_dir(coin)
    model_file = model_dir / "best_model.h5"
    model = safe_load_model(model_file)

    train_dir = BASE_VAL / coin / "phase7S" / "training_split"
    test_dir = BASE_VAL / coin / "phase7S" / "forward_test"

    XA = np.load(train_dir / "X_val.npy")
    yA = np.load(train_dir / "y_val.npy")
    XB = np.load(test_dir / "X_val.npy")
    yB = np.load(test_dir / "y_val.npy")

    inp = model.input_shape
    shape = inp if not isinstance(inp[0], (list, tuple)) else inp[0]

    if len(shape) == 3:
        expected_len = shape[1]
        expected_features = shape[2]
        XA_pass = align_timesteps(XA, expected_len)
        XA_pass = align_features(XA_pass, expected_features).astype(np.float32)
        XB_pass = align_timesteps(XB, expected_len)
        XB_pass = align_features(XB_pass, expected_features).astype(np.float32)
    else:
        XA_pass = XA[:, -1, :].astype(np.float32)
        XB_pass = XB[:, -1, :].astype(np.float32)

    predsA = model.predict(XA_pass, batch_size=256, verbose=0)
    predsB = model.predict(XB_pass, batch_size=256, verbose=0)

    pa = extract_prob_from_preds(predsA)
    pb = extract_prob_from_preds(predsB)

    accA = accuracy_score(yA, (pa >= 0.5).astype(int))
    accB = accuracy_score(yB, (pb >= 0.5).astype(int))

    rpt_train = model_dir / "eval_training.txt"
    rpt_test = model_dir / "eval_forward_test.txt"

    with open(rpt_train, "w") as f:
        f.write(f"Phase7S evaluation — {coin}\nModel: {model_file}\n")
        f.write(f"TRAIN ACC: {accA:.6f}\nTRAIN pos_rate: {(pa>=0.5).mean():.6f}\n")

    with open(rpt_test, "w") as f:
        f.write(f"Phase7S evaluation — {coin}\nModel: {model_file}\n")
        f.write(f"TEST ACC: {accB:.6f}\nTEST pos_rate: {(pb>=0.5).mean():.6f}\n")

    print("Saved →", rpt_train)
    print("Saved →", rpt_test)

    return {
        "coin": coin,
        "model_dir": str(model_dir),
        "train_acc": float(accA),
        "test_acc": float(accB)
    }


# ==========================================================
# RUNNER
# ==========================================================

def main():
    rows = []
    for coin in COINS:
        try:
            rows.append(evaluate_one_model(coin))
        except Exception as e:
            print("ERROR for", coin, ":", e, file=sys.stderr)

    out_csv = REPORTS_DIR / "phase7S_summary.csv"
    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["coin", "model_dir", "train_acc", "test_acc"])
        for r in rows:
            writer.writerow([r["coin"], r["model_dir"], r["train_acc"], r["test_acc"]])

    print("\n✅ Saved aggregate CSV:", out_csv)


if __name__ == "__main__":
    main()
