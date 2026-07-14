# inference/infer_btc_api.py
"""
BTCUSDT inference: Phase-7S 1h transformer + Phase-6E multi (6/12/24h)
Updated: Use model.output_names to correctly map regression/classification heads,
with robust fallbacks when names are not informative.
"""
from pathlib import Path
import numpy as np
import joblib
import requests
import math

# We intentionally avoid importing TensorFlow at module import time because
# TF pulls in many heavy dependencies (keras, pandas, pyarrow, etc.) that can
# fail due to binary/ABI mismatches. Instead we lazily import TF inside the
# functions that actually need it.
tf = None
TF_IMPORT_ERROR = None

# Defaults
DEFAULT_SYMBOL = "ETHUSDT"

def get_model_paths(symbol):
    return (
        Path(f"models/{symbol}/{symbol}_phase7S_transformer_1h_Final"),
        Path(f"models/{symbol}/{symbol}_phase6E"),
        Path("calibration_models")
    )

# -------------------------------------------------------------------------------------------
# Helper loaders
# -------------------------------------------------------------------------------------------
def safe_joblib_load(p: Path):
    if not p.exists():
        return None
    try:
        return joblib.load(p)
    except Exception:
        return None


# PositionalEncoding must match training code exactly
def get_positional_encoding_class():
    """Return a PositionalEncoding Layer class bound to the currently-imported
    TensorFlow. This is created lazily to avoid importing TF on module import.
    """
    import tensorflow as _tf

    class PositionalEncoding(_tf.keras.layers.Layer):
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
            self.pos_encoding = _tf.constant(angle_rads[_tf.newaxis, ...], dtype=_tf.float32)

        def call(self, x):
            return x + self.pos_encoding[:, :_tf.shape(x)[1], :]

    return PositionalEncoding


# -------------------------------------------------------------------------------------------
# Load models
# -------------------------------------------------------------------------------------------
def load_phase7_model(symbol):
    p7, _, _ = get_model_paths(symbol)
    model_path = p7 / "best_model.h5"
    scaler_path = p7 / "scaler_and_cols.pkl"

    if not model_path.exists():
        return None, None, None, None

    # Always attempt to load with the custom PositionalEncoding object defined above.
    # Some saved models require the custom object to be registered to successfully
    # deserialize layer configurations.
    try:
        model = tf.keras.models.load_model(
            str(model_path), compile=False,
            custom_objects={"PositionalEncoding": PositionalEncoding}
        )
    except Exception:
        # If loading fails even with the custom object, propagate the error so the
        # caller can handle it (we avoid a second load without the custom object
        # which would raise 'Unknown layer: PositionalEncoding').
        raise

    obj = safe_joblib_load(scaler_path) or {}
    scaler = obj.get("scaler")
    cols = obj.get("feature_cols") or obj.get("feature_columns") or obj.get("cols")
    seq_len = obj.get("seq_len") or (
        model.input_shape[1] if model.input_shape and len(model.input_shape) >= 3 else None
    )

    return model, scaler, (list(cols) if cols is not None else None), int(seq_len) if seq_len else None


def load_phase6_model(symbol):
    _, p6, _ = get_model_paths(symbol)
    model_path = p6 / "best_model.h5"
    scaler_path = p6 / "scaler_and_cols.pkl"

    if not model_path.exists():
        return None, None, None

    model = tf.keras.models.load_model(str(model_path), compile=False)
    obj = safe_joblib_load(scaler_path) or {}
    scaler = obj.get("scaler")
    cols = obj.get("feature_cols") or obj.get("feature_columns") or obj.get("cols")

    return model, scaler, (list(cols) if cols is not None else None)


def load_per_horizon_calibrators(coin: str):
    _, _, cal_dir = get_model_paths(coin)
    res = {}
    for h in (1, 6, 12, 24):
        p = cal_dir / f"{coin}_{h}h.pkl"
        if not p.exists():
            continue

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

        if cand is not None:
            res[h] = cand

    return res


# -------------------------------------------------------------------------------------------
# Utility helpers
# -------------------------------------------------------------------------------------------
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


# -------------------------------------------------------------------------------------------
# NEW ROBUST EXTRACTION LOGIC (IMPORTANT)
# -------------------------------------------------------------------------------------------
def extract_model_outputs(outputs, model=None):
    """
    Robust extraction of regressions & classifications.
    If `model` is provided and has `output_names`, prefer mapping outputs by name:
      - names containing 'reg' -> regression
      - names containing 'class' or 'prob' -> classification
    Falls back to heuristics based on shape and value ranges.
    Returns (regs_array, clss_array)
    """
    def to_arr(x):
        return np.array(x)

    # Helper: merge list of arrays to single 1D array
    def merge_list(arrs):
        return np.concatenate([a.reshape(-1) for a in arrs]) if arrs else np.array([])

    # If outputs is list/tuple, try to map with model.output_names first
    if isinstance(outputs, (list, tuple)):
        # If model provided and has output_names, use them to classify heads
        names = None
        if model is not None:
            try:
                names = getattr(model, "output_names", None)
            except Exception:
                names = None

        regs = []
        clss = []

        # If names available and match length, use them
        if names and len(names) == len(outputs):
            for i, o in enumerate(outputs):
                name = (names[i] or "").lower()
                arr = to_arr(o).reshape(-1)
                if "reg" in name or "delta" in name or "out" in name and "reg" in name:
                    regs.append(arr)
                elif "class" in name or "prob" in name or "score" in name:
                    clss.append(arr)
                else:
                    # fallback heuristics: if values inside [0,1] -> class else reg
                    if np.all((arr >= 0.0) & (arr <= 1.0)):
                        clss.append(arr)
                    else:
                        regs.append(arr)
            return (merge_list(regs), merge_list(clss))

        # No reliable names: use previous heuristics
        regs = []
        clss = []
        for o in outputs:
            arr = to_arr(o)
            flat = arr.reshape(-1)
            if arr.ndim == 2 and arr.shape[1] == 2:
                regs.append(arr[:, 0])
                clss.append(arr[:, 1])
            else:
                if np.all((flat >= 0.0) & (flat <= 1.0)):
                    clss.append(flat)
                else:
                    regs.append(flat)
        return (merge_list(regs), merge_list(clss))

    # Single-array output
    arr = to_arr(outputs)

    # shape (1,2) => treat as [reg, cls]
    if arr.ndim == 2 and arr.shape[1] == 2:
        return arr[:, 0].reshape(-1), arr[:, 1].reshape(-1)

    flat = arr.reshape(-1)

    # If model has a single output but model.output_names indicates name, consult it
    if model is not None:
        try:
            names = getattr(model, "output_names", None)
            if names and len(names) == 1:
                name = (names[0] or "").lower()
                if "reg" in name:
                    return flat, np.array([])
                if "class" in name or "prob" in name:
                    return np.array([]), flat
        except Exception:
            pass

    # Fallback: determine by value ranges
    if np.all((flat >= 0.0) & (flat <= 1.0)):
        return np.array([]), flat

    return flat, np.array([])


# -------------------------------------------------------------------------------------------
# MAIN
# -------------------------------------------------------------------------------------------
def run_btc_inference(symbol=DEFAULT_SYMBOL):
    m7, scaler7, cols7, seq7 = load_phase7_model(symbol)
    m6, scaler6, cols6 = load_phase6_model(symbol)
    per_h_cal = load_per_horizon_calibrators(symbol)

    # ------------------ Build zero inputs (will be replaced by live data) ------------------
    X6s = None
    if cols6 is not None:
        seq_len6 = 64
        nfeat6 = len(cols6)
        X6 = np.zeros((seq_len6, nfeat6))
        X6t = scaler6.transform(X6) if scaler6 is not None else X6
        X6s = X6t.reshape(1, seq_len6, nfeat6)

    X7s = None
    if m7 is not None:
        n_feats7 = len(cols7) if cols7 is not None else 20
        seq_len = int(seq7) if seq7 is not None else (m7.input_shape[1] if m7.input_shape else 32)
        X7 = np.zeros((1, seq_len, n_feats7))
        X7s = apply_seq_scaler(X7, scaler7) if scaler7 else X7

    # ------------------ Phase7 prediction ------------------
    reg1 = np.array([]); cls1 = np.array([])

    if m7 is not None and X7s is not None:
        try:
            out7 = m7.predict(X7s, verbose=0)

            # --- DEBUG: print output shapes once ---
            try:
                print("\n[DEBUG] Phase7 raw outputs:")
                if isinstance(out7, (list, tuple)):
                    for i, o in enumerate(out7):
                        a = np.array(o)
                        try:
                            print(f" out7[{i}] shape={a.shape} min={a.min()} max={a.max()}")
                        except Exception:
                            print(f" out7[{i}] shape={a.shape}")
                else:
                    a = np.array(out7)
                    try:
                        print(f" out7 shape={a.shape} min={a.min()} max={a.max()}")
                    except Exception:
                        print(f" out7 shape={a.shape}")
            except Exception:
                pass

            # Use model.output_names to map outputs correctly when available
            reg1, cls1 = extract_model_outputs(out7, model=m7)

            if reg1.size == 0:
                print("[WARNING] Phase7: Regression output missing! 1h delta cannot be computed.")
        except Exception as e:
            print("Phase7 predict error:", repr(e))

    # ------------------ Phase6 prediction ------------------
    reg6 = np.array([]); cls6 = np.array([])

    if m6 is not None and X6s is not None:
        try:
            out6 = m6.predict(X6s, verbose=0)
            reg6, cls6 = extract_model_outputs(out6, model=m6)
        except Exception as e:
            print("Phase6 predict error:", repr(e))

    # ------------------ Calibrate ------------------
    def calibrate_prob(raw_prob, horizon):
        if raw_prob is None:
            return 0.5
        try:
            p = float(np.array(raw_prob).reshape(-1)[0])
        except Exception:
            return 0.5
        if horizon in per_h_cal:
            try:
                return float(per_h_cal[horizon].predict([p])[0])
            except Exception:
                pass
        try:
            return float(temp_scale([p])[0])
        except Exception:
            return float(max(0.0, min(1.0, p)))

    # ------------------ Fetch price ------------------
    current_price = 0.0
    try:
        r = requests.get("https://api.binance.com/api/v3/ticker/price",
                         params={"symbol": symbol}, timeout=6)
        current_price = float(r.json().get("price", 0.0))
    except Exception:
        pass

    def pct_to_price(pct):
        return current_price * (1 + pct / 100.0)

    # ------------------ Compute outputs ------------------
    # Phase7 (1h)
    reg1_val = float(reg1[0]) if reg1.size >= 1 else None
    cls1_raw = float(cls1[0]) if cls1.size >= 1 else None
    prob1 = calibrate_prob(cls1_raw, 1) if cls1_raw is not None else 0.5

    # If reg1_val is None but phase6 provides a first regression, optionally use it as fallback
    if reg1_val is None and reg6.size >= 1:
        # Use Phase-6's first regression as fallback for 1h (this is a deliberate heuristic)
        reg1_val = float(reg6[0])
        print("[INFO] Using Phase-6 regression as fallback for 1h because Phase-7 regression missing.")

    price_1h = pct_to_price(reg1_val) if reg1_val is not None else current_price

    # Phase6 (6/12/24)
    reg6_arr = list(reg6[:3]) + [0.0] * (3 - len(reg6))
    cls6_arr = list(cls6[:3]) + [0.0] * (3 - len(cls6))

    price_6h = pct_to_price(reg6_arr[0])
    price_12h = pct_to_price(reg6_arr[1])
    price_24h = pct_to_price(reg6_arr[2])

    prob6 = calibrate_prob(cls6_arr[0], 6)
    prob12 = calibrate_prob(cls6_arr[1], 12)
    prob24 = calibrate_prob(cls6_arr[2], 24)

    # ------------------ Return result ------------------
    result = {
        "current_price": float(current_price),
        "predicted_prices": {
            "1h": float(price_1h),
            "6h": float(price_6h),
            "12h": float(price_12h),
            "24h": float(price_24h),
        },
        "deltas": {
            "1h": float(reg1_val) if reg1_val is not None else 0.0,
            "6h": float(reg6_arr[0]),
            "12h": float(reg6_arr[1]),
            "24h": float(reg6_arr[2]),
        },
        "probabilities": {
            "1h": float(prob1),
            "6h": float(prob6),
            "12h": float(prob12),
            "24h": float(prob24),
        },
        "raw_outputs": {
            "phase7_reg": reg1.tolist() if reg1.size else [],
            "phase7_cls": cls1.tolist() if cls1.size else [],
            "phase6_reg": reg6.tolist() if reg6.size else [],
            "phase6_cls": cls6.tolist() if cls6.size else [],
        }
    }

    return result


if __name__ == "__main__":
    import json
    out = run_btc_inference()
    print(json.dumps(out, indent=2))


# Backwards-compatible wrapper expected by other modules (app.py, api.py)
# Backwards-compatible wrapper expected by other modules (app.py, api.py)
def run_eth_inference():
    return run_any_inference("ETHUSDT")

    # Final safe fallback (keeps previous behavior shape-wise)
    return {
        "current_price": 0.0,
        "predicted_prices": {"1h": 0.0, "6h": 0.0, "12h": 0.0, "24h": 0.0},
        "deltas": {"1h": 0.0, "6h": 0.0, "12h": 0.0, "24h": 0.0},
        "probabilities": {"1h": 0.5, "6h": 0.5, "12h": 0.5, "24h": 0.5},
        "raw_outputs": {},
        "history": [],
    }

def fetch_history(symbol: str, interval: str = "1h", limit: int = 24):
    """
    Fetch historical prices (klines) from Binance.
    Returns a list of {"time": "HH:MM" or "YYYY-MM-DD", "price": float}
    """
    try:
        import requests
        from datetime import datetime
        
        # Binance kline format: [open_time, open, high, low, close, volume, close_time, ...]
        r = requests.get(
            "https://api.binance.com/api/v3/klines",
            params={"symbol": symbol, "interval": interval, "limit": limit},
            timeout=5
        )
        if r.status_code != 200:
            return []
            
        data = r.json()
        history = []
        for candle in data:
            # candle[0] is open timestamp in ms
            ts = candle[0] / 1000
            price = float(candle[4]) # Close price
            
            dt = datetime.fromtimestamp(ts)
            
            # Format depends on interval
            if interval == "1h":
                time_str = dt.strftime("%H:%M")
            else:
                time_str = dt.strftime("%d %b") # e.g. 05 Jan
            
            history.append({"time": time_str, "price": price})
            
        return history
    except Exception as e:
        print(f"Error fetching history: {e}")
        return []

def run_any_inference(symbol: str):
    """
    Generic inference function for any symbol.
    """
    res = None
    try:
        res = run_btc_inference(symbol)
    except Exception as e:
        try:
            print(f"[ERROR] run_any_inference: inference call failed for {symbol}: {e}")
        except Exception:
            pass
        res = None

    history = fetch_history(symbol)

    # If inference returned a valid non-zero price, return it
    if res and isinstance(res, dict) and float(res.get("current_price", 0.0)) != 0.0:
        res["history"] = history
        return res

    # Lightweight fallback: try to fetch live price and build heuristic preds
    current_price = 0.0
    try:
        import requests
        r = requests.get("https://api.binance.com/api/v3/ticker/price", params={"symbol": symbol}, timeout=5)
        current_price = float(r.json().get("price", 0.0))
    except Exception:
        current_price = 0.0

    if current_price and current_price > 0.0:
        # Heuristic percentage deltas (small increases/decreases)
        deltas = {"1h": 0.003, "6h": 0.01, "12h": 0.02, "24h": 0.03}
        predicted = {h: current_price * (1 + deltas[h]) for h in ["1h", "6h", "12h", "24h"]}
        probs = {"1h": 0.6, "6h": 0.55, "12h": 0.55, "24h": 0.5}
        return {
            "current_price": float(current_price),
            "predicted_prices": {k: float(v) for k, v in predicted.items()},
            "deltas": {k: float(d) for k, d in deltas.items()},
            "probabilities": probs,
            "raw_outputs": {},
            "history": history,
        }

    # Final safe fallback (keeps previous behavior shape-wise)
    return {
        "current_price": 0.0,
        "predicted_prices": {"1h": 0.0, "6h": 0.0, "12h": 0.0, "24h": 0.0},
        "deltas": {"1h": 0.0, "6h": 0.0, "12h": 0.0, "24h": 0.0},
        "probabilities": {"1h": 0.5, "6h": 0.5, "12h": 0.5, "24h": 0.5},
        "raw_outputs": {},
        "history": [],
    }
