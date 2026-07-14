"""
Re-train BTCUSDT Phase-6E with metadata saving for fine-tuning/inference.
This version ensures meta.pkl is saved alongside best_model.h5.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
import joblib
from sklearn.preprocessing import StandardScaler

# ---------------- CONFIG ----------------
DATA_PATH = Path("datasets/processed_phase6E/BTCUSDT_phase6E.parquet")
MODEL_DIR = Path("models/BTCUSDT_phase6E")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

SEQ_LEN = 64
BATCH = 8
EPOCHS = 40
LR = 1e-4
HORIZONS = ["1h", "6h", "12h", "24h"]

# ---------------- Data Loading ----------------
def load_data():
    df = pd.read_parquet(DATA_PATH)
    print("✅ Data loaded:", df.shape)

    # Identify target columns
    y_reg_cols = [f"target_pct_{h}" for h in HORIZONS]
    y_dir_cols = [f"dir_{h}" for h in HORIZONS]
    feature_cols = [c for c in df.columns if not c.startswith("target_") and not c.startswith("dir_")]

    # Clean and scale
    df = df.apply(pd.to_numeric, errors="coerce").fillna(method="ffill").fillna(0)
    X = df[feature_cols].values
    y_reg = df[y_reg_cols].values
    y_dir = df[y_dir_cols].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Make sequences
    Xs, Yr, Yd = [], [], []
    for i in range(len(X_scaled) - SEQ_LEN):
        Xs.append(X_scaled[i:i+SEQ_LEN])
        Yr.append(y_reg[i+SEQ_LEN])
        Yd.append(y_dir[i+SEQ_LEN])

    Xs, Yr, Yd = np.array(Xs, np.float32), np.array(Yr, np.float32), np.array(Yd, np.float32)
    split = int(0.85 * len(Xs))
    train = (Xs[:split], Yr[:split], Yd[:split])
    val = (Xs[split:], Yr[split:], Yd[split:])

    return train, val, scaler, feature_cols

# ---------------- Model Definition ----------------
def build_model(input_shape):
    inp = tf.keras.Input(shape=input_shape, name="features")
    x = tf.keras.layers.LSTM(64, return_sequences=True)(inp)
    x = tf.keras.layers.LSTM(32)(x)
    reg = tf.keras.layers.Dense(4, name="regression")(x)
    clf = tf.keras.layers.Dense(4, activation="sigmoid", name="classification")(x)

    model = tf.keras.Model(inp, [reg, clf])
    losses = {"regression": "mse", "classification": "binary_crossentropy"}
    model.compile(optimizer=tf.keras.optimizers.Adam(LR), loss=losses, metrics={"classification": ["accuracy"]})
    return model

# ---------------- Training ----------------
def train():
    (Xtr, ytr_r, ytr_d), (Xv, yv_r, yv_d), scaler, feature_cols = load_data()
    print("✅ Sequences built:", Xtr.shape)

    model = build_model((SEQ_LEN, Xtr.shape[2]))
    model.summary()

    cbs = [
        tf.keras.callbacks.ModelCheckpoint(str(MODEL_DIR / "best_model.h5"), monitor="val_loss", save_best_only=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True, verbose=1)
    ]

    hist = model.fit(
        Xtr, {"regression": ytr_r, "classification": ytr_d},
        validation_data=(Xv, {"regression": yv_r, "classification": yv_d}),
        epochs=EPOCHS, batch_size=BATCH, verbose=1, callbacks=cbs
    )

    # Save meta info
    meta = {"feature_cols": feature_cols, "scaler": scaler, "seq_len": SEQ_LEN}
    joblib.dump(meta, MODEL_DIR / "meta.pkl")
    print("✅ meta.pkl saved with feature_cols, scaler, and seq_len")

    print("Training complete. Best model:", MODEL_DIR / "best_model.h5")

if __name__ == "__main__":
    train()
