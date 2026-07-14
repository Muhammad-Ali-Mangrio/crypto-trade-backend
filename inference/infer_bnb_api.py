# infer_bnb_api.py
"""
BNBUSDT inference: Phase-7S 1h transformer + Phase-6E multi (6/12/24h)
"""

from pathlib import Path
import numpy as np
import joblib
import tensorflow as tf
from tensorflow.keras.utils import custom_object_scope
import requests
import json

SYMBOL = "BNBUSDT"
PHASE7_DIR = Path(f"models/{SYMBOL}/{SYMBOL}_phase7S_transformer_1h_Final")
PHASE6_DIR = Path(f"models/{SYMBOL}/{SYMBOL}_phase6E")
CALIB_DIR = Path("calibration_models")


# ------------------------ Custom Layer ------------------------
@tf.keras.utils.register_keras_serializable(package="custom_layers")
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


# ------------------------ Helpers ------------------------
def safe_joblib_load(p: Path):
    if not p.exists():
        return None
    try:
        return joblib.load(p)
    except Exception:
        return None


def temp_scale(probs, temperature=3.0):
    if probs is None:
        return None
    p = np.array(probs).astype(float).reshape(-1)
    eps = 1e-9
    p = np.clip(p, eps, 1 - eps)
    logits = np.log(p / (1 - p))
    scaled = 1.0 / (1.0 + np.exp(-logits / float(temperature)))
    return scaled


def apply_seq_scaler(X_seq, scaler):
    if scaler is None:
        return X_seq
    flat = X_seq.reshape(-1, X_seq.shape[2])
    try:
        flat_t = scaler.transform(flat)
    except Exception:
        flat_t = flat
    return flat_t.reshape(1, X_seq.shape[1], X_seq.shape[2])


def extract_model_outputs(outputs, model=None):
    def to_arr(x):
        return np.array(x)

    def merge_list(arrs):
        return np.concatenate([a.reshape(-1) for a in arrs]) if arrs else np.array([])

    if isinstance(outputs, (list, tuple)):
        names = getattr(model, "output_names", None) if model else None
        regs, clss = [], []

        if names and len(names) == len(outputs):
            for i, o in enumerate(outputs):
                name = (names[i] or "").lower()
                arr = to_arr(o).reshape(-1)
                if "reg" in name:
                    regs.append(arr)
                else:
                    clss.append(arr)
            return merge_list(regs), merge_list(clss)

        # fallback heuristic
        for o in outputs:
            arr = to_arr(o).reshape(-1)
            if np.all((arr >= 0.0) & (arr <= 1.0)):
                clss.append(arr)
            else:
                regs.append(arr)
        return merge_list(regs), merge_list(clss)

    arr = to_arr(outputs).reshape(-1)
    if np.all((arr >= 0.0) & (arr <= 1.0)):
        return np.array([]), arr
    return arr, np.array([])


# ------------------------ Load Models ------------------------
def load_phase7_model():
    model_path = PHASE7_DIR / "best_model.h5"
    scaler_path = PHASE7_DIR / "scaler_and_cols.pkl"
    if not model_path.exists():
        return None, None, None, None

    obj = safe_joblib_load(scaler_path) or {}
    scaler = obj.get("scaler")
    cols = obj.get("feature_cols") or obj.get("feature_columns") or obj.get("cols")
    seq_len = obj.get("seq_len") or None

    # Load with custom_object_scope
    with custom_object_scope({'PositionalEncoding': PositionalEncoding}):
        model = tf.keras.models.load_model(str(model_path), compile=False)

    return model, scaler, list(cols) if cols else None, int(seq_len) if seq_len else None


def load_phase6_model():
    model_path = PHASE6_DIR / "best_model.h5"
    scaler_path = PHASE6_DIR / "scaler_and_cols.pkl"
    if not model_path.exists():
        return None, None, None
    model = tf.keras.models.load_model(str(model_path), compile=False)
    obj = safe_joblib_load(scaler_path) or {}
    scaler = obj.get("scaler")
    cols = obj.get("feature_cols") or obj.get("feature_columns") or obj.get("cols")
    return model, scaler, list(cols) if cols else None


def load_per_horizon_calibrators(coin: str):
    res = {}
    for h in (1, 6, 12, 24):
        p = CALIB_DIR / f"{coin}_{h}h.pkl"
        obj = safe_joblib_load(p)
        if obj is None:
            continue
        cand = None
        if hasattr(obj, "predict"):
            cand = obj
        elif isinstance(obj, dict):
            for k in ("iso", "calibrator", "model"):
                if k in obj and hasattr(obj[k], "predict"):
                    cand = obj[k]
                    break
        if cand:
            res[h] = cand
    return res


# ------------------------ Float Casting for JSON ------------------------
def cast_floats(obj):
    if isinstance(obj, dict):
        return {k: cast_floats(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [cast_floats(v) for v in obj]
    elif isinstance(obj, (np.float32, np.float64)):
        return float(obj)
    else:
        return obj


# ------------------------ Main Inference ------------------------
def run_bnb_inference():
    m7, scaler7, cols7, seq7 = load_phase7_model()
    m6, scaler6, cols6 = load_phase6_model()
    per_h_cal = load_per_horizon_calibrators(SYMBOL)

    # Phase6 input
    X6s = None
    if cols6:
        nfeat6 = len(cols6)
        X6 = np.zeros((1, 1, nfeat6))
        X6s = apply_seq_scaler(X6, scaler6) if scaler6 else X6

    # Phase7 input
    X7s = None
    if m7:
        n_feats7 = len(cols7) if cols7 else 20
        seq_len7 = int(seq7) if seq7 else (m7.input_shape[1] if m7.input_shape else 1)
        X7 = np.zeros((1, seq_len7, n_feats7))
        X7s = apply_seq_scaler(X7, scaler7) if scaler7 else X7

    # ------------------ Predictions ------------------
    reg1, cls1 = np.array([]), np.array([])
    if m7 and X7s is not None:
        out7 = m7.predict(X7s, verbose=0)
        reg1, cls1 = extract_model_outputs(out7, model=m7)

    reg6, cls6 = np.array([]), np.array([])
    if m6 and X6s is not None:
        out6 = m6.predict(X6s, verbose=0)
        reg6, cls6 = extract_model_outputs(out6, model=m6)

    cls6_arr = list(cls6[:3]) + [0.5] * (3 - len(cls6))
    reg6_arr = list(reg6[:3]) + [0.0] * (3 - len(reg6))

    # ------------------ Price Fetch ------------------
    current_price = 0.0
    try:
        r = requests.get("https://api.binance.com/api/v3/ticker/price",
                         params={"symbol": SYMBOL}, timeout=6)
        current_price = float(r.json().get("price", 0.0))
    except Exception:
        pass

    def pct_to_price(pct):
        return current_price * (1 + pct / 100.0)

    # ------------------ Compute outputs ------------------
    price_1h = pct_to_price(float(reg1[0]) if reg1.size else reg6_arr[0])
    price_6h = pct_to_price(reg6_arr[0])
    price_12h = pct_to_price(reg6_arr[1])
    price_24h = pct_to_price(reg6_arr[2])

    prob1 = float(temp_scale([cls1[0]])[0]) if cls1.size else float(temp_scale([cls6_arr[0]])[0])

    result_raw = {
        "current_price": current_price,
        "predicted_prices": {
            "1h": price_1h,
            "6h": price_6h,
            "12h": price_12h,
            "24h": price_24h,
        },
        "deltas": {
            "1h": float(reg1[0]) if reg1.size else reg6_arr[0],
            "6h": reg6_arr[0],
            "12h": reg6_arr[1],
            "24h": reg6_arr[2],
        },
        "probabilities": {
            "1h": prob1,
            "6h": float(temp_scale([cls6_arr[0]])[0]),
            "12h": float(temp_scale([cls6_arr[1]])[0]),
            "24h": float(temp_scale([cls6_arr[2]])[0]),
        },
        "raw_outputs": {
            "phase7_reg": reg1.tolist() if reg1.size else [],
            "phase7_cls": cls1.tolist() if cls1.size else [],
            "phase6_reg": reg6.tolist() if reg6.size else [],
            "phase6_cls": cls6.tolist() if cls6.size else [],
        }
    }

    return cast_floats(result_raw)


if __name__ == "__main__":
    out = run_bnb_inference()
    print(json.dumps(out, indent=2))
