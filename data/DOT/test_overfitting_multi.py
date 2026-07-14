import numpy as np
import pandas as pd
import tensorflow as tf
from pathlib import Path
from sklearn.metrics import mean_squared_error, accuracy_score
from sklearn.preprocessing import StandardScaler

# ==========================================
# CONFIG
# ==========================================
SYMBOL = "DOTUSDT"
MODEL_DIR = Path(f"models/{SYMBOL}/{SYMBOL}_phase6E_multi")
MODEL_FILE = MODEL_DIR / "best_model.h5"
DATA_FILE = Path(f"datasets/processed/{SYMBOL}/processed_phase4/{SYMBOL}_phase4.parquet")

HORIZONS = [6, 12, 24]

# ==========================================
# LOAD DATA
# ==========================================
def load_data():
    print(f"📂 Loading dataset: {DATA_FILE}")
    df = pd.read_parquet(DATA_FILE)

    # Target columns
    reg_targets = [f"target_pct_{h}h" for h in HORIZONS]
    cls_targets = [f"dir_{h}h" for h in HORIZONS]

    # Drop time columns and targets
    drop_cols = [
        "15m_timestamp", "1m_timestamp", "1h_timestamp",
        "4h_timestamp", "1d_timestamp"
    ] + reg_targets + cls_targets

    features = df.drop(columns=drop_cols, errors="ignore")
    y_reg = df[reg_targets]
    y_cls = df[cls_targets]

    from sklearn.model_selection import train_test_split
    X_train, X_val, y_reg_train, y_reg_val, y_cls_train, y_cls_val = train_test_split(
        features, y_reg, y_cls, test_size=0.1, shuffle=False
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    print(f"✅ Data loaded: Train={X_train_scaled.shape}, Val={X_val_scaled.shape}")
    return X_val_scaled, y_reg_val, y_cls_val

# ==========================================
# EVALUATE MODEL
# ==========================================
def evaluate_model():
    X_val, y_reg_val, y_cls_val = load_data()

    print(f"🧠 Loading model: {MODEL_FILE}")
    model = tf.keras.models.load_model(str(MODEL_FILE), compile=False)

    preds = model.predict(X_val, verbose=1)

    # First 3 outputs = regression heads, next 3 = classification heads
    preds_reg = np.array(preds[:3]).squeeze().T
    preds_cls = np.array(preds[3:]).squeeze().T

    print("\n=========== DOTUSDT PHASE6 MULTI VALIDATION TEST ===========")
    for i, h in enumerate(HORIZONS):
        rmse = mean_squared_error(y_reg_val.iloc[:, i], preds_reg[:, i], squared=False)
        acc = accuracy_score(y_cls_val.iloc[:, i], (preds_cls[:, i] >= 0.5).astype(int))
        print(f"{h:2}h → RMSE: {rmse:.6f} | DIR_ACC: {acc:.4f}")
    print("=============================================================")


if __name__ == "__main__":
    evaluate_model()
