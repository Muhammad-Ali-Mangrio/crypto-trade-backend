# data/lstm_infer_btc_phase_final.py
"""
Inference for Phase-Final BTC model.
Outputs per-horizon: percent, direction, confidence (0-100%).
Reads:
 - models/BTCUSDT_phase_final/best_model.h5
 - models/BTCUSDT_phase_final/scaler_and_meta.pkl
 - datasets/processed_phase_final/BTCUSDT_phase_final.parquet (to get last window & current anchor)
"""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
import math

MODEL_DIR = Path("models/BTCUSDT_phase_final")
MODEL_FILE = MODEL_DIR / "best_model.h5"
META_FILE = MODEL_DIR / "scaler_and_meta.pkl"
PHASE_FILE = Path("datasets/processed_phase_final/BTCUSDT_phase_final.parquet")
TRAIN_REPORT = MODEL_DIR / "training_report.txt"

HORIZONS = ["1h", "6h", "12h", "24h"]

def load_meta():
    if not META_FILE.exists():
        raise FileNotFoundError("Meta not found. Run training first.")
    return joblib.load(META_FILE)

def read_report_dir_acc():
    # parse training_report.txt to extract DIR_ACC if present
    if not TRAIN_REPORT.exists():
        return None
    txt = TRAIN_REPORT.read_text()
    dir_accs = {}
    for h in HORIZONS:
        token = f"{h}:"
        idx = txt.find(token)
        if idx == -1:
            continue
        # read that line
        line = txt[idx: idx + 120].splitlines()[0]
        # attempt to extract DIR_ACC=...
        if "DIR_ACC=" in line:
            try:
                val = float(line.split("DIR_ACC=")[1].split()[0].strip().strip(","))
                dir_accs[h] = val
            except Exception:
                pass
        else:
            # try last float in line
            parts = [p.strip().strip(",") for p in line.split()]
            for p in reversed(parts):
                try:
                    f = float(p)
                    if 0.0 <= f <= 1.0:
                        dir_accs[h] = f
                        break
                except:
                    continue
    return dir_accs

def confidence_score(pred_pct, hist_std, val_dir_acc=None):
    # base_conf = tanh(|pred| / hist_std)
    denom = hist_std if hist_std > 0 else 1e-6
    base = math.tanh(min(10.0, abs(pred_pct) / (denom + 1e-9)))
    # scale to [0,1]; incorporate validation directional accuracy (if available)
    if val_dir_acc is None:
        conf = base
    else:
        # combine as weighted geometric mean (prefers both)
        conf = base * 0.6 + val_dir_acc * 0.4
    # map to percent 0-100
    return max(0.0, min(1.0, conf))

def main():
    if not MODEL_FILE.exists():
        raise FileNotFoundError("Model not found. Train first.")
    if not PHASE_FILE.exists():
        raise FileNotFoundError("Phase file not found. Run create script first.")
    meta = load_meta()
    scaler = meta["scaler"]
    feat_cols = meta["feature_cols"]
    seq_len = meta.get("seq_len", 48)
    hist_pct_std = meta.get("hist_pct_std", [1e-6]*len(HORIZONS))

    df = pd.read_parquet(PHASE_FILE)
    # build X_last
    Xraw = df[feat_cols].select_dtypes(include=[np.number]).fillna(0).astype(np.float32)
    if len(Xraw) < seq_len:
        raise RuntimeError("Not enough rows to build input window")
    X_last = Xraw.values[-seq_len:]
    X_scaled = scaler.transform(X_last)
    X_input = np.expand_dims(X_scaled, axis=0)

    model = tf.keras.models.load_model(str(MODEL_FILE), compile=False)
    pred = model.predict(X_input, verbose=0)[0]  # shape (4,)

    # get anchor current price
    if "1h_close" not in df.columns:
        raise RuntimeError("1h_close missing in phase file")
    current = float(df["1h_close"].values[-1])

    # load training report dir_acc if present
    dir_accs_report = read_report_dir_acc()

    out_lines = []
    out_lines.append(f"📌 Timestamp (UTC): {pd.Timestamp.utcnow().isoformat()}")
    out_lines.append(f"💰 Anchor (1h_close): {current:.6f}")
    out_lines.append("")
    out_lines.append("📈 Predictions:")
    for i, h in enumerate(HORIZONS):
        pct = float(pred[i])
        price_est = current * (1.0 + pct)
        direction = "UP" if pct >= 0 else "DOWN"
        hist_std = hist_pct_std[i] if i < len(hist_pct_std) else 1e-6
        val_dir_acc = dir_accs_report.get(h) if dir_accs_report else None
        conf = confidence_score(pct, hist_std, val_dir_acc)
        pct_display = pct * 100.0
        conf_pct = conf * 100.0
        out_lines.append(f"→ {h}: {pct_display:+.2f}% → {price_est:.6f} | {direction} ({conf_pct:.0f}% confidence)")
    out_lines.append("")
    out_lines.append("✅ Inference done.")
    print("\n".join(out_lines))

if __name__ == "__main__":
    main()
