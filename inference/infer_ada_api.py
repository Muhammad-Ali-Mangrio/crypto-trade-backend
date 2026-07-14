# inference/infer_ada_api.py
"""
ADA inference: Phase-7S 1h transformer + Phase-6E multi (6/12/24h)
Handles scalers, sequence shaping, calibrators, and output mapping.
"""
from pathlib import Path
import numpy as np
import joblib
import tensorflow as tf
import math

SYMBOL = "ADAUSDT"
PHASE7_DIR = Path(f"models/{SYMBOL}/{SYMBOL}_phase7S_transformer_1h_Final")
PHASE6_DIR = Path(f"models/{SYMBOL}/{SYMBOL}_phase6E")
CALIB_DIR = Path("calibration_models")

# --------------------------
# Utils
# --------------------------
def safe_joblib_load(p: Path):
    if not p.exists():
        return None
    try:
        return joblib.load(p)
    except Exception:
        return None

# --------------------------
# JSON-safe float conversion
# --------------------------
def to_float(x):
    """Convert numpy types to python floats recursively."""
    if isinstance(x, (np.float32, np.float64)):
        return float(x)
    if isinstance(x, np.ndarray):
        return [to_float(v) for v in x.tolist()]
    if isinstance(x, list):
        return [to_float(v) for v in x]
    return x

# --------------------------
# Phase7 Loader
# --------------------------
def load_phase7_model():
    model_path = PHASE7_DIR / "best_model.h5"
    scaler_path = PHASE7_DIR / "scaler_and_cols.pkl"
    if not model_path.exists():
        return None, None, None, None
    # custom object for PositionalEncoding
    class PositionalEncoding(tf.keras.layers.Layer):
        def __init__(self, seq_len=None, d_model=None, **kwargs):
            super().__init__(**kwargs)
            self.seq_len = seq_len
            self.d_model = d_model

        def get_config(self):
            return {**super().get_config(), "seq_len": self.seq_len, "d_model": self.d_model}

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

    model = tf.keras.models.load_model(str(model_path), compile=False,
                                       custom_objects={"PositionalEncoding": PositionalEncoding})
    obj = safe_joblib_load(scaler_path) or {}
    scaler = obj.get("scaler")
    cols = obj.get("feature_cols") or obj.get("feature_columns") or obj.get("cols")
    seq_len = obj.get("seq_len") or (model.input_shape[1] if model.input_shape and len(model.input_shape) >= 3 else None)
    return model, scaler, list(cols) if cols is not None else None, int(seq_len) if seq_len is not None else None

# --------------------------
# Phase6 Loader
# --------------------------
def load_phase6_model():
    model_path = PHASE6_DIR / "best_model.h5"
    scaler_path = PHASE6_DIR / "scaler_and_cols.pkl"
    if not model_path.exists():
        raise FileNotFoundError(model_path)
    model = tf.keras.models.load_model(str(model_path), compile=False)
    obj = safe_joblib_load(scaler_path) or {}
    scaler = obj.get("scaler")
    cols = obj.get("feature_cols") or obj.get("feature_columns") or obj.get("cols")
    return model, scaler, list(cols) if cols is not None else None

# --------------------------
# Calibrators
# --------------------------
def load_coin_calibrator(coin: str):
    p = CALIB_DIR / f"{coin}_iso.pkl"
    obj = safe_joblib_load(p)
    if obj is None:
        return None
    cand = None
    if hasattr(obj, "predict"):
        cand = obj
    elif isinstance(obj, dict):
        for k in ("iso", "calibrator", "model"):
            tmp = obj.get(k)
            if tmp is not None and hasattr(tmp, "predict"):
                cand = tmp
                break
    if cand is None:
        return None
    def fn(probs):
        arr = np.array(probs).reshape(-1)
        try:
            out = cand.predict(arr)
            return np.clip(np.array(out).reshape(-1), 0.0, 1.0)
        except Exception:
            return None
    return fn

def load_per_horizon_calibrators(coin: str):
    res = {}
    for h in (6, 12, 24, 1):
        p = CALIB_DIR / f"{coin}_{h}h.pkl"
        obj = safe_joblib_load(p)
        if obj is None:
            continue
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
    scaled = 1 / (1 + np.exp(-logits / float(temperature)))
    return scaled

def apply_seq_scaler(X_seq, scaler):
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

def extract_model_outputs(outputs):
    if isinstance(outputs, (list, tuple)):
        regs = []
        clss = []
        for idx, o in enumerate(outputs):
            arr = np.array(o).reshape(-1)
            if len(outputs) == 6:
                if idx <= 2:
                    regs.append(arr)
                else:
                    clss.append(arr)
            else:
                if np.all((arr >= 0.0) & (arr <= 1.0)):
                    clss.append(arr)
                else:
                    regs.append(arr)
        regs = np.concatenate(regs) if len(regs) else np.array([])
        clss = np.concatenate(clss) if len(clss) else np.array([])
        return regs, clss
    else:
        arr = np.array(outputs)
        if arr.ndim == 2:
            k = arr.shape[1]
            if k == 6:
                return arr[0, :3], arr[0, 3:]
            if k == 3:
                return arr.reshape(-1), np.array([])
            if k == 2:
                return np.array([arr[0,0]]), np.array([arr[0,1]])
            return arr.reshape(-1), np.array([])
        return arr.reshape(-1), np.array([])

# --------------------------
# Main Inference
# --------------------------
def run_ada_inference():
    # load models
    m7, scaler7, cols7, seq7 = load_phase7_model()
    m6, scaler6, cols6 = load_phase6_model()

    # build inputs (zeros for now)
    X6 = np.zeros((1, len(cols6)), dtype=float)
    X6s = scaler6.transform(X6) if scaler6 else X6

    X7s = None
    if m7 is not None:
        n_feats7 = len(cols7) if cols7 else len(cols6)
        seq7 = seq7 or 32
        X7 = np.zeros((1, seq7, n_feats7), dtype=float)
        if scaler7:
            X7s = apply_seq_scaler(X7, scaler7)
        elif scaler6 and len(cols6) == n_feats7:
            X7s = apply_seq_scaler(X7, scaler6)
        else:
            X7s = X7

    # ----------------------
    # Phase7 Predict
    # ----------------------
    reg1 = cls1 = np.array([])
    if m7 is not None and X7s is not None:
        try:
            out7 = m7.predict(X7s, verbose=0)
            reg1, cls1 = extract_model_outputs(out7)
        except Exception as e:
            print("Phase7 predict error:", e)

    # ----------------------
    # Phase6 Predict
    # ----------------------
    reg6 = cls6 = np.array([])
    try:
        out6 = m6.predict(X6s, verbose=0)
        if isinstance(out6, (list, tuple)) and len(out6) == 2:
            reg6 = np.array(out6[0]).reshape(-1)
            cls6 = np.array(out6[1]).reshape(-1)
        else:
            reg6, cls6 = extract_model_outputs(out6)
    except Exception as e:
        print("Phase6 predict error:", e)
        raise

    # ----------------------
    # Calibrators
    # ----------------------
    coin_cal_fn = load_coin_calibrator(SYMBOL)
    per_h_cal = load_per_horizon_calibrators(SYMBOL)
    def calibrate_prob(raw_prob, horizon):
        if raw_prob is None:
            return 0.5
        p = float(np.array(raw_prob).reshape(-1)[0])
        if coin_cal_fn is not None:
            try:
                return float(coin_cal_fn([p])[0])
            except Exception:
                pass
        if horizon in per_h_cal:
            try:
                return float(per_h_cal[horizon].predict([p])[0])
            except Exception:
                pass
        try:
            return float(temp_scale([p])[0])
        except Exception:
            return max(0.0, min(1.0, p))

    # ----------------------
    # Current price
    # ----------------------
    current_price = 0.0
    try:
        import requests
        r = requests.get("https://api.binance.com/api/v3/ticker/price", params={"symbol": SYMBOL}, timeout=6)
        r.raise_for_status()
        current_price = float(r.json().get("price", 0.0))
    except Exception:
        current_price = 0.0

    # ----------------------
    # Map outputs safely
    # ----------------------
    reg6_full = np.zeros(3)
    cls6_full = np.zeros(3)
    for i in range(min(3, len(reg6))):
        reg6_full[i] = reg6[i]
    for i in range(min(3, len(cls6))):
        cls6_full[i] = cls6[i]

    reg1_val = float(reg1[0]) if reg1.size >= 1 else 0.0
    cls1_prob = calibrate_prob(cls1[0], 1) if cls1.size >= 1 else 0.5

    reg6_pct, reg12_pct, reg24_pct = reg6_full
    cls6_prob, cls12_prob, cls24_prob = [calibrate_prob(c, h) for c, h in zip(cls6_full, [6, 12, 24])]

    # ----------------------
    # Predicted prices
    # ----------------------
    def pct_to_price(pct):
        return float(current_price) * (1.0 + pct/100.0)

    return {
        "current_price": to_float(current_price),
        "predicted_prices": to_float({
            "1h": pct_to_price(reg1_val),
            "6h": pct_to_price(reg6_pct),
            "12h": pct_to_price(reg12_pct),
            "24h": pct_to_price(reg24_pct),
        }),
        "deltas": to_float({
            "1h": reg1_val,
            "6h": reg6_pct,
            "12h": reg12_pct,
            "24h": reg24_pct,
        }),
        "probabilities": to_float({
            "1h": cls1_prob,
            "6h": cls6_prob,
            "12h": cls12_prob,
            "24h": cls24_prob,
        }),
        "raw_outputs": to_float({
            "phase7_reg": reg1.tolist() if reg1.size else [],
            "phase7_cls": cls1.tolist() if cls1.size else [],
            "phase6_reg": reg6_full.tolist(),
            "phase6_cls": cls6_full.tolist(),
        })
    }

# ----------------------
# Test-run
# ----------------------
if __name__ == "__main__":
    import pprint, json
    out = run_ada_inference()
    pprint.pprint(out)
    print(json.dumps(out, indent=2))
