"""
combine_btc_models.py — Final Version (Dual-Input Compatible)
-------------------------------------------------------------
Combines Phase-7 Stage-1 (1h) and Phase-6E (6h/12h/24h) models
into one unified multi-horizon model with two separate inputs.

Outputs:
  models/BTCUSDT_combined/
    ├── final_model.keras
    ├── final_scalers.pkl
    └── final_report.txt
"""

import tensorflow as tf
import joblib
from pathlib import Path
import numpy as np


# === Paths ===
PHASE7_DIR = Path("models/BTCUSDT_phase7_stage1")
PHASE6_DIR = Path("models/BTCUSDT_phase6E")
COMBINED_DIR = Path("models/BTCUSDT_combined")
COMBINED_DIR.mkdir(parents=True, exist_ok=True)

PHASE7_MODEL = PHASE7_DIR / "best_model.h5"
PHASE6_MODEL = PHASE6_DIR / "best_model.h5"
PHASE7_SCALER = PHASE7_DIR / "scaler_and_cols.pkl"
PHASE6_SCALER = PHASE6_DIR / "scaler_and_cols.pkl"
PHASE7_REPORT = PHASE7_DIR / "training_report.txt"
PHASE6_REPORT = PHASE6_DIR / "training_report.txt"


# === Custom losses (for Phase-6E) ===
HORIZON_LOSS_WEIGHTS = np.array([1.6, 1.3, 1.0, 0.9], dtype=np.float32)

def weighted_mse(weights):
    w = tf.constant(weights.reshape((1, -1)), dtype=tf.float32)
    def loss(y_true, y_pred):
        per = tf.math.squared_difference(y_true, y_pred)
        return tf.reduce_mean(per * w)
    return loss

def weighted_bce(weights):
    w = tf.constant(weights.reshape((1, -1)), dtype=tf.float32)
    def loss(y_true, y_pred):
        eps = 1e-7
        y_pred = tf.clip_by_value(y_pred, eps, 1.0 - eps)
        per = -(y_true*tf.math.log(y_pred)+(1-y_true)*tf.math.log(1-y_pred))
        return tf.reduce_mean(per * w)
    return loss


# === Combined Wrapper ===
class CombinedBTCModel(tf.keras.Model):
    """
    Unified wrapper combining Phase-7 (1h) + Phase-6E (6h/12h/24h).
    Takes two separate inputs to satisfy each submodel's expected shape.
    """
    def __init__(self, model_1h, model_multi):
        super().__init__()
        self.model_1h = model_1h
        self.model_multi = model_multi

    def call(self, inputs):
        x1h, xmulti = inputs
        reg1h, dir1h = self.model_1h(x1h)
        reg_multi, dir_multi = self.model_multi(xmulti)
        reg_out = tf.concat([reg1h, reg_multi[:, 1:]], axis=1)
        dir_out = tf.concat([dir1h, dir_multi[:, 1:]], axis=1)
        return reg_out, dir_out


def combine_models():
    print("\n🔍 Loading Phase-7 and Phase-6E models...")

    model_1h = tf.keras.models.load_model(PHASE7_MODEL)
    custom_objs = {
        "weighted_mse": weighted_mse(HORIZON_LOSS_WEIGHTS),
        "weighted_bce": weighted_bce(HORIZON_LOSS_WEIGHTS),
        "loss": weighted_mse(HORIZON_LOSS_WEIGHTS),
    }
    model_multi = tf.keras.models.load_model(PHASE6_MODEL, custom_objects=custom_objs)
    print("✅ Models loaded successfully.")

    # === Build combined model ===
    print("\n🔧 Creating unified CombinedBTCModel...")
    combined_model = CombinedBTCModel(model_1h, model_multi)
    combined_model.compile(optimizer="adam",
                           loss=["mse", "binary_crossentropy"])

    # === Save in modern Keras format ===
    save_path = COMBINED_DIR / "final_model.keras"
    combined_model.save(save_path)
    print(f"✅ Final combined model saved → {save_path}")

    # === Save combined scalers ===
    s7 = joblib.load(PHASE7_SCALER)
    s6 = joblib.load(PHASE6_SCALER)
    scalers_bundle = {
        "scaler_1h": s7["scaler"],
        "scaler_multi": s6["scaler"],
        "feature_cols_1h": s7["feature_cols"],
        "feature_cols_multi": s6["feature_cols"],
        "seq_len_1h": s7["seq_len"],
        "seq_len_multi": s6["seq_len"],
    }
    joblib.dump(scalers_bundle, COMBINED_DIR / "final_scalers.pkl")
    print(f"✅ Scaler bundle saved → {COMBINED_DIR/'final_scalers.pkl'}")

    # === Merge reports ===
    report_lines = [
        "===============================================",
        " BITCOIN PRICE PREDICTION — COMBINED MODEL",
        "===============================================\n"
    ]

    if PHASE7_REPORT.exists():
        report_lines.append("[1H Metrics] Phase-7 Stage-1:")
        report_lines.extend(Path(PHASE7_REPORT).read_text(encoding="utf-8").splitlines())
        report_lines.append("")

    if PHASE6_REPORT.exists():
        report_lines.append("[6H / 12H / 24H Metrics] Phase-6E:")
        for ln in Path(PHASE6_REPORT).read_text(encoding="utf-8").splitlines():
            if any(h in ln for h in ["6h", "12h", "24h"]):
                report_lines.append(ln)
        report_lines.append("")

    final_report = "\n".join(report_lines)
    (COMBINED_DIR / "final_report.txt").write_text(final_report, encoding="utf-8")

    print("\n🧾 Combined Training Report:\n")
    print(final_report)
    print(f"\n✅ Final combined report saved → {COMBINED_DIR/'final_report.txt'}")

    # === Sanity check (two separate dummy inputs) ===
    print("\n🔎 Sanity check: forward pass with two inputs...")
    x1h = tf.random.normal((1, s7["seq_len"], len(s7["feature_cols"])))
    xmulti = tf.random.normal((1, s6["seq_len"], len(s6["feature_cols"])))
    reg_out, dir_out = combined_model([x1h, xmulti])
    print(f"Reg output shape: {reg_out.shape}, Dir output shape: {dir_out.shape}")
    print("✅ Combined model verified successfully.")


if __name__ == "__main__":
    combine_models()
