# data/train_1h_model.py
"""
Train BTCUSDT 1h Prediction Model
- Uses features from datasets/processed_1h/BTCUSDT_1h_features.csv
- Trains dense model with regression + classification heads
- Saves best model + scaler + columns
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
import joblib

# ------------------ CONFIG ------------------
DATA_PATH = Path("datasets/processed_1h/BTCUSDT_1h_features.csv")
MODEL_DIR = Path("models/BTCUSDT_1h")
MODEL_DIR.mkdir(parents=True, exist_ok=True)
# --------------------------------------------

def load_data():
    print("📊 Loading dataset...")
    df = pd.read_csv(DATA_PATH)
    print(f"✅ Loaded data: {df.shape}")

    # Drop missing values (esp. fundingRate)
    df = df.dropna().reset_index(drop=True)

    feature_cols = [
        "open", "high", "low", "close", "volume", "trades",
        "openInterest", "ema_8", "ema_21", "rsi_14", "atr_14",
        "macd", "macd_signal", "macd_diff", "obv", "vol_roc_5", "ema8_gt_21"
    ]

    X = df[feature_cols].values
    y_cls = df["dir_1h"].values
    y_reg = df["target_pct_1h"].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    print(f"✅ Loaded data: X={X_scaled.shape}, y_cls={y_cls.shape}, y_reg={y_reg.shape}")

    # Save scaler + feature columns
    joblib.dump({"scaler": scaler, "cols": feature_cols}, str(MODEL_DIR / "scaler_and_cols.pkl"))

    return X_scaled, y_cls, y_reg


def build_model(input_dim):
    inp = layers.Input(shape=(input_dim,))
    x = layers.Dense(128, activation="relu")(inp)
    x = layers.Dropout(0.2)(x)
    x = layers.Dense(64, activation="relu")(x)

    out_cls = layers.Dense(1, activation="sigmoid", name="classification")(x)
    out_reg = layers.Dense(1, activation="linear", name="regression")(x)

    model = models.Model(inp, [out_reg, out_cls])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss={
            "regression": "mse",
            "classification": "binary_crossentropy"
        },
        metrics={"classification": ["accuracy"]}
    )
    return model


def train():
    X, y_cls, y_reg = load_data()

    # Split into train/validation
    X_train, X_val, y_cls_train, y_cls_val, y_reg_train, y_reg_val = train_test_split(
        X, y_cls, y_reg, test_size=0.15, random_state=42, shuffle=True
    )

    model = build_model(X.shape[1])

    best_model_path = str(MODEL_DIR / "best_model.h5")  # ✅ Ensure it's a string

    ckpt = callbacks.ModelCheckpoint(
        filepath=best_model_path,
        monitor="val_loss",
        save_best_only=True,
        mode="min"
    )
    early = callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)
    reduce_lr = callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-6)
    csv_logger = callbacks.CSVLogger(str(MODEL_DIR / "training_log.csv"), append=False)

    print("🚀 Starting training...")
    hist = model.fit(
        X_train,
        {"regression": y_reg_train, "classification": y_cls_train},
        validation_data=(X_val, {"regression": y_reg_val, "classification": y_cls_val}),
        epochs=50,
        batch_size=32,
        callbacks=[ckpt, early, reduce_lr, csv_logger],
        verbose=1
    )

    model.save(str(MODEL_DIR / "final_model.h5"))
    print(f"✅ Training complete. Best model saved at: {best_model_path}")

    # Evaluate validation set
    val_pred_reg, val_pred_cls = model.predict(X_val)
    rmse = np.sqrt(np.mean((val_pred_reg.squeeze() - y_reg_val) ** 2))
    cls_acc = np.mean((val_pred_cls.squeeze() > 0.5) == y_cls_val)

    print("\n📈 Validation Metrics:")
    print(f"RMSE: {rmse:.6f}")
    print(f"Direction Accuracy: {cls_acc:.4f}")
    print("\n✅ All artifacts saved to:", MODEL_DIR)


if __name__ == "__main__":
    train()
