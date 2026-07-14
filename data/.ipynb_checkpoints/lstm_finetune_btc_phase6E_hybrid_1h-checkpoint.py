# data/lstm_finetune_btc_phase6E_hybrid_1h.py
"""
Hybrid fine-tuning for Phase-6E (1h target only)
- Keeps 6h/12h/24h weights intact
- Refines only 1h regression + direction outputs
- Uses stable normalization + hybrid weighted loss
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, optimizers
from sklearn.preprocessing import StandardScaler
import joblib
from pathlib import Path

# =========================================================
# CONFIG
# =========================================================
DATA_PATH = Path("datasets/processed_phase6E/BTCUSDT_phase6E.parquet")
BASE_MODEL_PATH = Path("models/BTCUSDT_phase6E/best_model.h5")
SCALER_PATH = Path("models/BTCUSDT_phase6E/scaler_and_cols.pkl")
SAVE_DIR = Path("models/BTCUSDT_phase6E_finetune_1h")
SAVE_DIR.mkdir(parents=True, exist_ok=True)

SEQ_LEN = 64
BATCH = 8
EPOCHS = 25
LR = 1e-4
REG_WEIGHT = 0.4
CLASS_WEIGHT = 0.6

# =========================================================
# LOAD AND PREPARE DATA
# =========================================================
def load_and_prepare():
    print("📂 Loading dataset...")
    df = pd.read_parquet(DATA_PATH)

    # Drop datetime-like columns
    for col in df.columns:
        if "time" in col or "date" in col:
            df = df.drop(columns=[col])

    if "target_1h" not in df.columns or "dir_1h" not in df.columns:
        raise ValueError("Dataset missing required columns: target_1h, dir_1h")

    # Load scaler
    scaler, feature_cols = joblib.load(SCALER_PATH)
    feature_cols = [c for c in feature_cols if c in df.columns]

    X_all = scaler.transform(df[feature_cols].astype(np.float32))
    y_reg = df["target_1h"].astype(np.float32).values
    y_dir = df["dir_1h"].astype(np.float32).values

    # Build sequences
    X, y_r, y_d = [], [], []
    for i in range(len(X_all) - SEQ_LEN):
        X.append(X_all[i:i + SEQ_LEN])
        y_r.append(y_reg[i + SEQ_LEN])
        y_d.append(y_dir[i + SEQ_LEN])
    X, y_r, y_d = np.array(X), np.array(y_r), np.array(y_d)

    # Split
    split = int(len(X) * 0.85)
    Xtr, Xv = X[:split], X[split:]
    ytr_r, yv_r = y_r[:split], y_r[split:]
    ytr_d, yv_d = y_d[:split], y_d[split:]

    print(f"✅ Data ready: Xtr={Xtr.shape}, Xv={Xv.shape}")
    return (Xtr, ytr_r, ytr_d), (Xv, yv_r, yv_d)

# =========================================================
# MODEL DEFINITION
# =========================================================
def build_model(input_shape):
    inp = layers.Input(shape=input_shape)
    x = layers.LSTM(64, return_sequences=True)(inp)
    x = layers.LSTM(32)(x)
    x = layers.Dropout(0.2)(x)
    shared = layers.Dense(32, activation="relu")(x)

    out_reg = layers.Dense(1, name="regression")(shared)
    out_dir = layers.Dense(1, activation="sigmoid", name="classification")(shared)

    model = models.Model(inp, [out_reg, out_dir])
    return model

# =========================================================
# TRAINING
# =========================================================
def fine_tune():
    (Xtr, ytr_r, ytr_d), (Xv, yv_r, yv_d) = load_and_prepare()

    base_model = tf.keras.models.load_model(BASE_MODEL_PATH, compile=False)
    print("🔗 Loaded base Phase-6E model weights")

    model = build_model((SEQ_LEN, Xtr.shape[-1]))

    # Transfer base weights partially
    for i, layer in enumerate(model.layers):
        if i < len(base_model.layers):
            try:
                layer.set_weights(base_model.layers[i].get_weights())
            except Exception:
                pass

    opt = optimizers.Adam(learning_rate=LR)
    model.compile(
        optimizer=opt,
        loss={
            "regression": "mse",
            "classification": "binary_crossentropy"
        },
        loss_weights={"regression": REG_WEIGHT, "classification": CLASS_WEIGHT},
        metrics={"classification": ["accuracy"]}
    )

    # Convert paths to string for ModelCheckpoint
    cbs = [
        callbacks.ModelCheckpoint(
            str(SAVE_DIR / "best_model_1h.h5"),
            save_best_only=True,
            monitor="val_loss",
            mode="min"
        ),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6),
        callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True)
    ]

    hist = model.fit(
        Xtr,
        {"regression": ytr_r, "classification": ytr_d},
        validation_data=(Xv, {"regression": yv_r, "classification": yv_d}),
        epochs=EPOCHS,
        batch_size=BATCH,
        callbacks=cbs,
        verbose=1,
    )

    # Evaluate
    preds_r, preds_d = model.predict(Xv)
    rmse = np.sqrt(np.mean(np.square(yv_r - preds_r.flatten())))
    dir_acc = np.mean((preds_d.flatten() > 0.5) == yv_d)

    print("\n✅ Fine-tune completed.")
    print(f"RMSE_1h = {rmse:.6f}, DIR_ACC_1h = {dir_acc:.4f}")

    # Save metrics
    report_path = SAVE_DIR / "finetune_report_1h.txt"
    with open(report_path, "w") as f:
        f.write(
            f"Fine-tuned 1h model report\n"
            f"RMSE_1h={rmse:.6f}\nDIR_ACC_1h={dir_acc:.4f}\n"
            f"Config: SEQ_LEN={SEQ_LEN}, BATCH={BATCH}, EPOCHS={EPOCHS}, LR={LR}\n"
        )
    print(f"📝 Report saved to: {report_path}")

# =========================================================
if __name__ == "__main__":
    fine_tune()
