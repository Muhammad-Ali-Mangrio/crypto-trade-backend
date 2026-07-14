# inference/infer_dot_api.py
"""
DOTUSDT inference combining:
 - Phase-7S Transformer (1h) -> regression (pct) + classification (prob)
 - Phase-6E Multi (6h,12h,24h) -> regressions (pct) + classifications (prob)
 - Per-horizon isotonic calibrators when available (preferred)
 - Temperature-scaling fallback if no per-horizon calibrator

Notes:
 - This file is defensive: it will load models/scalers if present and fall back to defaults.
 - Replace the "build live features" sections with your real feature builder (from klines -> build_features -> build_feature_matrix_for_model).
"""
from pathlib import Path
import numpy as np
import joblib
import tensorflow as tf
import math
import requests

# ----------------------
# Config / Paths
# ----------------------
SYMBOL = "DOTUSDT"

PHASE7_DIR = Path(f"models/{SYMBOL}/{SYMBOL}_phase7S_transformer_1h_Final")
PHASE6_DIR = Path(f"models/{SYMBOL}/{SYMBOL}_phase6E")
CALIB_DIR = Path("calibration_models")

# ----------------------
# Helpers
# ----------------------
def safe_joblib_load(p: Path):
    if not p.exists():
        return None
    try:
        return joblib.load(p)
    except Exception:
        return None

# PositionalEncoding shim for loading phase7 transformer
class PositionalEncoding(tf.keras.layers.Layer):
    def __init__(self, seq_len=None, d_model=None, **kwargs):
        super().__init__(**kwargs)
        self.seq_len = seq_len
        self.d_model = d_model

    def get_config(self):
        return {**super().get_config(), "seq_len": self.seq_len, "d_model": self.d_model}

    def build(self, input_shape):
        seq_len = int(self.seq_len) if self.seq_len is not None else int(input_shape[1])
        d_model = int(self.d_model) if self.d_model is not None else int(input_shape[2])
        positions = np.arange(seq_len)[:, np.newaxis]
        dims = np.arange(d_model)[np.newaxis, :]
        angles = 1 / np.power(10000, (2 * (dims // 2)) / d_model)
        angle_rads = positions * angles
        angle_rads[:, 0::2] = np.sin(angle_rads[:, 0::2])
        angle_rads[:, 1::2] = np.cos(angle_rads[:, 1::2])
        self.pos_encoding = tf.constant(angle_rads[np.newaxis, ...], dtype=tf.float32)

    def call(self, x):
        return x + self.pos_encoding[:, :tf.shape(x)[1], :]

# ----------------------
# Load models & scalers
# ----------------------
def load_phase7_model():
    """
    Returns (model_or_None, scaler_or_None, feature_cols_or_None, seq_len_or_None)
    """
    model_path = PHASE7_DIR / "best_model.h5"
    scaler_path = PHASE7_DIR / "scaler_and_cols.pkl"
    if not model_path.exists():
        return None, None, None, None

    try:
        model = tf.keras.models.load_model(str(model_path), compile=False,
                                           custom_objects={"PositionalEncoding": PositionalEncoding})
    except Exception:
        # try without custom_objects (in case saved without it)
        model = tf.keras.models.load_model(str(model_path), compile=False)

    obj = safe_joblib_load(scaler_path) or {}
    scaler = obj.get("scaler")
    cols = obj.get("feature_cols") or obj.get("feature_columns") or obj.get("cols")
    seq_len = obj.get("seq_len") or (model.input_shape[1] if model.input_shape and len(model.input_shape) >= 3 else None)
    return model, scaler, list(cols) if cols is not None else None, int(seq_len) if seq_len is not None else None

def load_phase6_model():
    """
    Returns (model, scaler, feature_cols)
    Phase6 multi is usually a dense model expecting shape (None, n_features)
    """
    model_path = PHASE6_DIR / "best_model.h5"
    scaler_path = PHASE6_DIR / "scaler_and_cols.pkl"
    if not model_path.exists():
        return None, None, None

    model = tf.keras.models.load_model(str(model_path), compile=False)
    obj = safe_joblib_load(scaler_path) or {}
    scaler = obj.get("scaler")
    cols = obj.get("feature_cols") or obj.get("feature_columns") or obj.get("cols")
    return model, scaler, list(cols) if cols is not None else None

# ----------------------
# Calibrators
# ----------------------
def load_per_horizon_calibrators(coin: str):
    """
    Load per-horizon calibrators if present. Filenames expected: {coin}_1h.pkl, {coin}_6h.pkl, etc.
    Returns dict: {1: calibrator_obj, 6: calibrator_obj, ...}
    """
    res = {}
    for h in (1, 6, 12, 24):
        p = CALIB_DIR / f"{coin}_{h}h.pkl"
        if not p.exists():
            continue
        obj = safe_joblib_load(p)
        if obj is None:
            continue
        # Accept direct object with predict or dict containing one
        cand = None
        if hasattr(obj, "predict"):
            cand = obj
        elif isinstance(obj, dict):
            for k in ("iso", "calibrator", "model"):
                tmp = obj.get(k)
                if tmp is not None and hasattr(tmp, "predict"):
                    cand = tmp
                    break
        if cand is not None:
            res[h] = cand
    return res

def temp_scale(probs, temperature=3.0):
    if probs is None:
        return None
    p = np.array(probs).astype(float).reshape(-1)
    eps = 1e-9
    p = np.clip(p, eps, 1 - eps)
    logits = np.log(p / (1 - p))
    scaled = 1.0 / (1.0 + np.exp(-logits / float(temperature)))
    return scaled

# ----------------------
# Scaling helpers
# ----------------------
def apply_seq_scaler(X_seq, scaler):
    """
    X_seq shape: (1, seq_len, n_feats)
    scaler: sklearn transformer fitted on feature-columns per-timestep
    """
    if scaler is None:
        return X_seq
    seq_len = X_seq.shape[1]
    n_feats = X_seq.shape[2]
    flat = X_seq.reshape(seq_len, n_feats)
    try:
        flat_t = scaler.transform(flat)
    except Exception:
        flat_t = flat
    return flat_t.reshape(1, seq_len, n_feats)

# ----------------------
# Output extractor
# ----------------------
def extract_model_outputs(outputs):
    """
    Robustly extract regression and classification arrays from different model output shapes.
    Returns (regs_array, clss_array) both 1D numpy arrays (may be empty).
    """
    if isinstance(outputs, (list, tuple)):
        regs = []
        clss = []
        for idx, o in enumerate(outputs):
            arr = np.array(o).reshape(-1)
            # heuristic: values in [0,1] likely classification probs
            if np.all((arr >= 0.0) & (arr <= 1.0)):
                clss.append(arr)
            else:
                regs.append(arr)
        if len(regs) == 0:
            regs_arr = np.array([])
        else:
            regs_arr = np.concatenate(regs)
        if len(clss) == 0:
            cls_arr = np.array([])
        else:
            cls_arr = np.concatenate(clss)
        return regs_arr, cls_arr
    else:
        arr = np.array(outputs)
        if arr.ndim == 2:
            # attempt to split half/half
            k = arr.shape[1]
            if k == 2:
                return np.array([arr[0, 0]]), np.array([arr[0, 1]])
            if k == 6:
                # first 3 regs, next 3 cls
                return arr[0, :3], arr[0, 3:]
            if k == 3:
                # ambiguous: treat as regs (multi-reg)
                return arr.reshape(-1), np.array([])
        return arr.reshape(-1), np.array([])

# ----------------------
# Inference run
# ----------------------
def run_dot_inference():
    # load models/scalers
    m7, scaler7, cols7, seq7 = load_phase7_model()
    m6, scaler6, cols6 = load_phase6_model()
    per_h_cal = load_per_horizon_calibrators(SYMBOL)

    # NOTE: Replace the "build live feature" placeholders with your feature builder
    # For now we create zero inputs with matching shapes so you can test the pipeline.
    # --- Phase6 input (dense) ---
    X6s = None
    if cols6 is not None:
        X6 = np.zeros((1, len(cols6)), dtype=float)
        if scaler6 is not None:
            try:
                X6s = scaler6.transform(X6)
            except Exception:
                X6s = X6
        else:
            X6s = X6

    # --- Phase7 input (sequence) ---
    X7s = None
    if m7 is not None:
        n_feats7 = len(cols7) if cols7 is not None else (len(cols6) if cols6 is not None else None)
        seq_len = int(seq7) if seq7 is not None else (m7.input_shape[1] if m7.input_shape and len(m7.input_shape) >= 3 else 32)
        if n_feats7 is None:
            n_feats7 = len(cols6) if cols6 is not None else 20
        X7 = np.zeros((1, seq_len, n_feats7), dtype=float)
        if scaler7 is not None:
            X7s = apply_seq_scaler(X7, scaler7)
        elif scaler6 is not None and len(cols6) == n_feats7:
            # reuse dense scaler (per-timestep) if feature sets identical
            X7s = apply_seq_scaler(X7, scaler6)
        else:
            X7s = X7

    # Predict phase7 (1h)
    reg1 = np.array([]); cls1 = np.array([])
    if m7 is not None and X7s is not None:
        try:
            out7 = m7.predict(X7s, verbose=0)
            reg1, cls1 = extract_model_outputs(out7)
        except Exception as e:
            # keep empty arrays on failure
            print("Phase7 predict error:", repr(e))
            reg1 = np.array([]); cls1 = np.array([])

    # Predict phase6 (6/12/24)
    reg6 = np.array([]); cls6 = np.array([])
    if m6 is not None and X6s is not None:
        try:
            out6 = m6.predict(X6s, verbose=0)
            reg6, cls6 = extract_model_outputs(out6)
        except Exception as e:
            print("Phase6 predict error:", repr(e))
            reg6 = np.array([]); cls6 = np.array([])

    # ----------------------
    # Calibration function: PER-HORIZON calibrators take precedence
    # ----------------------
    def calibrate_prob(raw_prob, horizon):
        """
        raw_prob: scalar or array-like
        horizon: int (1,6,12,24)
        Priority:
          1) per-horizon calibrator (must exist)
          2) temperature scaling fallback
        """
        if raw_prob is None or (isinstance(raw_prob, (np.ndarray, list)) and len(np.array(raw_prob).reshape(-1)) == 0):
            return 0.5
        p = float(np.array(raw_prob).reshape(-1)[0])

        # Use per-horizon calibrator if present (preferred)
        if horizon in per_h_cal:
            cand = per_h_cal[horizon]
            try:
                out = cand.predict([p])
                return float(np.clip(np.array(out).reshape(-1)[0], 0.0, 1.0))
            except Exception:
                pass

        # fallback: temperature scale
        try:
            return float(temp_scale([p])[0])
        except Exception:
            return max(0.0, min(1.0, p))

    # ----------------------
    # Current price
    # ----------------------
    current_price = 0.0
    try:
        r = requests.get("https://api.binance.com/api/v3/ticker/price", params={"symbol": SYMBOL}, timeout=6)
        r.raise_for_status()
        current_price = float(r.json().get("price", 0.0))
    except Exception:
        current_price = 0.0

    # ----------------------
    # Map/reg values (treat regressions as PCT values)
    # ----------------------
    def pct_to_price(pct):
        # pct like -0.7 -> price = current_price * (1 - 0.7/100)
        return float(current_price) * (1.0 + float(pct) / 100.0)

    # phase7 (1h)
    reg1_val = float(reg1[0]) if reg1.size >= 1 else None
    cls1_raw = float(cls1[0]) if cls1.size >= 1 else None
    prob1 = calibrate_prob(cls1_raw, 1) if cls1_raw is not None else 0.5
    price_1h = pct_to_price(reg1_val) if reg1_val is not None else float(current_price)

    # phase6 (6/12/24) - ensure length 3
    reg6_arr = np.zeros(3, dtype=float)
    cls6_arr = np.zeros(3, dtype=float)
    for i in range(min(3, reg6.size)):
        reg6_arr[i] = float(reg6[i])
    for i in range(min(3, cls6.size)):
        cls6_arr[i] = float(cls6[i])

    prob6 = calibrate_prob(cls6_arr[0] if cls6_arr.size >= 1 else None, 6)
    prob12 = calibrate_prob(cls6_arr[1] if cls6_arr.size >= 2 else None, 12)
    prob24 = calibrate_prob(cls6_arr[2] if cls6_arr.size >= 3 else None, 24)

    price_6h = pct_to_price(reg6_arr[0]) if reg6_arr.size >= 1 else float(current_price)
    price_12h = pct_to_price(reg6_arr[1]) if reg6_arr.size >= 2 else float(current_price)
    price_24h = pct_to_price(reg6_arr[2]) if reg6_arr.size >= 3 else float(current_price)

    # prepare final outputs
    final_pred_prices = {
        "1h": float(price_1h),
        "6h": float(price_6h),
        "12h": float(price_12h),
        "24h": float(price_24h),
    }
    final_deltas = {
        "1h": float(reg1_val) if reg1_val is not None else 0.0,
        "6h": float(reg6_arr[0]),
        "12h": float(reg6_arr[1]),
        "24h": float(reg6_arr[2]),
    }
    final_probs = {
        "1h": float(prob1),
        "6h": float(prob6),
        "12h": float(prob12),
        "24h": float(prob24),
    }

    raw = {
        "phase7_reg": reg1.tolist() if reg1.size else [],
        "phase7_cls": cls1.tolist() if cls1.size else [],
        "phase6_reg": reg6.tolist() if reg6.size else [],
        "phase6_cls": cls6.tolist() if cls6.size else [],
    }

    return {
        "current_price": float(current_price),
        "predicted_prices": final_pred_prices,
        "deltas": final_deltas,
        "probabilities": final_probs,
        "raw_outputs": raw
    }


# ----------------------
# Test-run
# ----------------------
if __name__ == "__main__":
    import json, pprint
    out = run_dot_inference()
    pprint.pprint(out)
    print(json.dumps(out, indent=2))
