import numpy as np, pandas as pd, tensorflow as tf
from tensorflow.keras import layers, models, callbacks, optimizers
from sklearn.preprocessing import StandardScaler
import joblib
from pathlib import Path

# ==============================
# Paths and Config
# ==============================
DATA_PATH = Path("datasets/processed_phase6E/BTCUSDT_phase6E.parquet")
BASE_MODEL_PATH = Path("models/BTCUSDT_phase6E/best_model.h5")
SCALER_PATH = Path("models/BTCUSDT_phase6E/scaler_and_cols.pkl")
SAVE_DIR = Path("models/BTCUSDT_phase6E_finetune_1h_adapter")
SAVE_DIR.mkdir(parents=True, exist_ok=True)

SEQ_LEN, BATCH, EPOCHS, LR = 64, 8, 25, 1e-5

# ==============================
# Load data
# ==============================
def load_data():
    df = pd.read_parquet(DATA_PATH)
    df = df[[c for c in df.columns if not any(x in c.lower() for x in ["time", "date"])]]

    # --- Load scaler ---
    data = joblib.load(SCALER_PATH)
    if isinstance(data, tuple) and len(data) == 2:
        scaler, feature_cols = data
    elif isinstance(data, dict):
        scaler, feature_cols = data.get("scaler"), data.get("feature_cols")
    else:
        # Older version: only scaler
        scaler, feature_cols = data, list(df.columns)

    print(f"✅ Using scaler expecting {len(feature_cols)} features")

    # --- Fix: Add any missing columns to match scaler ---
    for c in feature_cols:
        if c not in df.columns:
            df[c] = 0.0  # neutral fill

    # Reorder columns
    df = df[feature_cols]

    # --- Apply scaling ---
    try:
        X_all = scaler.transform(df.astype(np.float32))
    except Exception as e:
        print("⚠️ Scaling failed, adjusting for column mismatch...")
        X_all = np.zeros((len(df), len(feature_cols)), dtype=np.float32)
        common_cols = [c for c in feature_cols if c in df.columns]
        X_all[:, :len(common_cols)] = scaler.transform(df[common_cols].astype(np.float32))

    y_reg = df["target_1h"].values
    y_dir = df["dir_1h"].astype(np.float32).values

    X, y_r, y_d = [], [], []
    for i in range(len(X_all) - SEQ_LEN):
        X.append(X_all[i:i + SEQ_LEN])
        y_r.append(y_reg[i + SEQ_LEN])
        y_d.append(y_dir[i + SEQ_LEN])
    X, y_r, y_d = np.array(X), np.array(y_r), np.array(y_d)

    split = int(len(X) * 0.85)
    return (X[:split], X[split:], y_r[:split], y_r[split:], y_d[:split], y_d[split:])

# ==============================
# Fine-tuning
# ==============================
def fine_tune():
    Xtr, Xv, ytr_r, yv_r, ytr_d, yv_d = load_data()

    base = tf.keras.models.load_model(BASE_MODEL_PATH, compile=False)
    base.trainable = False

    # Detect shared layer
    shared_output_layer = None
    for lname in ["lstm_1", "lstm", "features"]:
        if lname in [l.name for l in base.layers]:
            shared_output_layer = lname
    if not shared_output_layer:
        raise RuntimeError("❌ No shared LSTM layer found in base model!")

    feature_extractor = models.Model(base.input, base.get_layer(shared_output_layer).output)

    inp = layers.Input(shape=(SEQ_LEN, Xtr.shape[-1]))
    x = feature_extractor(inp)
    x = layers.Dense(32, activation="relu")(x)
    x = layers.Dense(16, activation="relu")(x)
    out_reg = layers.Dense(1, name="regression")(x)
    out_dir = layers.Dense(1, activation="sigmoid", name="classification")(x)

    adapter = models.Model(inp, [out_reg, out_dir])

    adapter.compile(
        optimizer=optimizers.Adam(LR),
        loss={"regression": "mse", "classification": "binary_crossentropy"},
        loss_weights={"regression": 0.5, "classification": 0.5},
        metrics={"classification": ["accuracy"]},
    )

    cbs = [
        callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True),
        callbacks.ModelCheckpoint(str(SAVE_DIR / "adapter_best.h5"),
                                  save_best_only=True, monitor="val_loss", mode="min"),
    ]

    print("🚀 Starting adapter fine-tuning (1h only)...")
    adapter.fit(
        Xtr,
        {"regression": ytr_r, "classification": ytr_d},
        validation_data=(Xv, {"regression": yv_r, "classification": yv_d}),
        epochs=EPOCHS,
        batch_size=BATCH,
        callbacks=cbs,
        verbose=1,
    )

    preds_r, preds_d = adapter.predict(Xv)
    rmse = np.sqrt(np.mean((yv_r - preds_r.flatten()) ** 2))
    dir_acc = np.mean((preds_d.flatten() > 0.5) == yv_d)

    print(f"\n✅ Adapter fine-tune completed.\nRMSE_1h={rmse:.5f}, DIR_ACC_1h={dir_acc:.4f}")
    with open(SAVE_DIR / "adapter_report.txt", "w") as f:
        f.write(f"RMSE_1h={rmse:.5f}\nDIR_ACC_1h={dir_acc:.4f}\n")

# ==============================
# Run
# ==============================
if __name__ == "__main__":
    fine_tune()
