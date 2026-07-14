# data/hybrid_infer_btc_phase7_6E.py  (Fixed v2)

from pathlib import Path
import joblib
import pandas as pd
import numpy as np
import tensorflow as tf
import requests
from datetime import datetime

# --- Configuration ---
PHASE7_MODEL_DIR = Path("models/BTCUSDT/BTCUSDT_phase7S_transformer_1h_Final")
PHASE6E_MODEL_DIR = Path("models/BTCUSDT/BTCUSDT_phase6E")
DATA_FILE = Path("datasets/processed_phase6E/BTCUSDT_phase6E.parquet")
HORIZONS = ["1h", "6h", "12h", "24h"]
BINANCE_URL = "https://api.binance.com/api/v3/ticker/price?symbol=BTCUSDT"

# --- Dummy loss fix for old models ---
def dummy_loss(y_true, y_pred):
    return tf.reduce_mean(tf.square(y_true - y_pred))

def load_model_and_meta(model_dir: Path):
    model_path = model_dir / "best_model.h5"
    meta_path = model_dir / "scaler_and_cols.pkl"
    if not model_path.exists():
        raise FileNotFoundError(f"❌ Missing model: {model_path}")
    if not meta_path.exists():
        raise FileNotFoundError(f"❌ Missing scaler meta: {meta_path}")

    model = tf.keras.models.load_model(
        str(model_path),
        custom_objects={
            "loss": dummy_loss,
            "regression_loss": dummy_loss,
            "classification_loss": dummy_loss,
        },
        compile=False,
    )
    meta = joblib.load(meta_path)
    return model, meta

def prepare_input(meta, df):
    """Prepare model-ready input with safe feature fallback."""
    seq_len = int(meta.get("seq_len", 48))
    scaler = meta["scaler"]
    feature_cols = meta["feature_cols"]

    # Drop non-numeric timestamp columns
    tscols = [c for c in df.columns if "timestamp" in c.lower() or "date" in c.lower()]
    df = df.drop(columns=tscols, errors="ignore")

    # Fill missing features with zeros (for backward compatibility)
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        print(f"⚠️ Missing {len(missing)} features from dataset: {missing[:6]}{'...' if len(missing)>6 else ''}")
        for c in missing:
            df[c] = 0.0

    feat_df = df[feature_cols].astype(np.float32)
    X_all = scaler.transform(feat_df.values)
    if len(X_all) < seq_len:
        raise RuntimeError("Not enough rows for seq_len inference.")
    X_input = X_all[-seq_len:].reshape(1, seq_len, X_all.shape[1])
    return X_input

def get_live_btc_price():
    try:
        r = requests.get(BINANCE_URL, timeout=10)
        r.raise_for_status()
        return float(r.json()["price"])
    except Exception as e:
        print(f"⚠️ Binance price fetch failed: {e}")
        return None

def hybrid_infer():
    print("📂 Loading models...")
    model_1h, meta_1h = load_model_and_meta(PHASE7_MODEL_DIR)
    model_multi, meta_multi = load_model_and_meta(PHASE6E_MODEL_DIR)
    print("✅ Models loaded successfully.\n")

    df = pd.read_parquet(DATA_FILE)
    print(f"✅ Loaded dataset: {df.shape}\n")

    X_input_1h = prepare_input(meta_1h, df)
    X_input_multi = prepare_input(meta_multi, df)

    print("🧠 Running inference...\n")
    preds_1h = model_1h.predict(X_input_1h, verbose=0)
    preds_multi = model_multi.predict(X_input_multi, verbose=0)

    pct_1h = float(preds_1h[0][0]) if isinstance(preds_1h, (list, tuple)) else float(preds_1h[0])
    prob_1h = float(preds_1h[1][0]) if isinstance(preds_1h, (list, tuple)) else 0.5

    if isinstance(preds_multi, (list, tuple)) and len(preds_multi) >= 2:
        pct_multi, prob_multi = preds_multi
        pct_multi, prob_multi = pct_multi[0], prob_multi[0]
    else:
        pct_multi, prob_multi = preds_multi[0], np.zeros(4)

    pct_all = [pct_1h, *pct_multi[1:]] if len(pct_multi) >= 4 else [pct_1h, *pct_multi]
    prob_all = [prob_1h, *prob_multi[1:]] if len(prob_multi) >= 4 else [prob_1h, *prob_multi]

    curr_price = get_live_btc_price()
    if not curr_price:
        curr_price = float(df["15m_close"].iloc[-1])
        print("⚠️ Using dataset fallback last close.\n")

    now = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")

    print("📈 BTCUSDT Hybrid Prediction Summary")
    print(f"⏰ {now}")
    print(f"💰 Current Binance Price: {curr_price:,.2f}\n")

    for i, h in enumerate(HORIZONS):
        pct = pct_all[i]
        prob = prob_all[i]
        direction = "UP" if prob >= 0.5 else "DOWN"
        confidence = prob if prob >= 0.5 else (1 - prob)
        pred_price = curr_price * (1 + pct / 100.0)
        print(f"→ {h:>3}: {direction:<4} | Δ%={pct:+.3f}% | conf={confidence*100:.1f}% | est={pred_price:,.2f}")

    print("\n✅ Inference completed using live Binance BTC price.")

if __name__ == "__main__":
    hybrid_infer()
