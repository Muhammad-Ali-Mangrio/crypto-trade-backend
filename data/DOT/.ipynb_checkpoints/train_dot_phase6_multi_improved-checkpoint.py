"""
DOTUSDT Phase6 Multi Improved Model
-----------------------------------
Trains 6h, 12h, and 24h regression + classification heads using processed_phase4 dataset.

Saves:
- models/DOTUSDT/DOTUSDT_phase6_multi_improved/best_model.h5
- models/DOTUSDT/DOTUSDT_phase6_multi_improved/training_report.txt
"""

import os
import traceback
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers

# =========================================
# CONFIG
# =========================================
SYMBOL = "DOTUSDT"
DATA_FILE = Path("datasets/processed/DOTUSDT/processed_phase4/DOTUSDT_phase4.parquet")
OUT_DIR = Path(f"models/{SYMBOL}/{SYMBOL}_phase6_multi_improved")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# =========================================
# DATA LOADING
# =========================================
def load_data():
    print("📦 Loading dataset...")
    df = pd.read_parquet(DATA_FILE)

    # Horizons to predict
    HORIZONS = [6, 12, 24]

    # Target columns
    reg_targets = [f"target_pct_{h}h" for h in HORIZONS]
    cls_targets = [f"dir_{h}h" for h in HORIZONS]

    # Drop timestamps + targets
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

    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    print(f"✅ Data ready: Train={X_train_scaled.shape}, Val={X_val_scaled.shape}")
    return X_train_scaled, X_val_scaled, y_reg_train, y_reg_val, y_cls_train, y_cls_val

# =========================================
# MODEL CREATION
# =========================================
def build_model(input_dim):
    inputs = keras.Input(shape=(input_dim,))
    x = layers.Dense(256, activation="relu", kernel_regularizer=regularizers.l2(1e-4))(inputs)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dense(64, activation="relu")(x)

    # Regression heads
    reg_outputs = [
        layers.Dense(1, name=f"regression_{h}h")(x)
        for h in [6, 12, 24]
    ]

    # Classification heads
    cls_outputs = [
        layers.Dense(1, activation="sigmoid", name=f"classification_{h}h")(x)
        for h in [6, 12, 24]
    ]

    outputs = reg_outputs + cls_outputs
    model = keras.Model(inputs=inputs, outputs=outputs)

    losses = {
        f"regression_{h}h": "mse" for h in [6, 12, 24]
    }
    losses.update({
        f"classification_{h}h": "binary_crossentropy" for h in [6, 12, 24]
    })

    metrics = {
        f"classification_{h}h": "accuracy" for h in [6, 12, 24]
    }

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-4),
        loss=losses,
        metrics=metrics
    )
    return model

# =========================================
# TRAINING FUNCTION
# =========================================
def run_training():
    X_train, X_val, y_reg_train, y_reg_val, y_cls_train, y_cls_val = load_data()
    model = build_model(X_train.shape[1])
    model.summary()

    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=12, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=6, verbose=1),
        keras.callbacks.ModelCheckpoint(str(OUT_DIR / "best_model.h5"), monitor="val_loss", save_best_only=True)
    ]

    history = model.fit(
        X_train,
        [y_reg_train.iloc[:, i] for i in range(3)] +
        [y_cls_train.iloc[:, i] for i in range(3)],
        validation_data=(X_val, [y_reg_val.iloc[:, i] for i in range(3)] +
                         [y_cls_val.iloc[:, i] for i in range(3)]),
        epochs=80,
        batch_size=64,
        verbose=1,
        callbacks=callbacks
    )

    # =========================================
    # EVALUATION
    # =========================================
    print("\n🔍 Evaluating best model...")
    best = keras.models.load_model(str(OUT_DIR / "best_model.h5"), compile=True)
    preds = best.predict(X_val, verbose=1)

    # Regression predictions
    preds_reg = np.array(preds[:3]).squeeze().T
    preds_cls = np.array(preds[3:]).squeeze().T

    from sklearn.metrics import mean_squared_error, accuracy_score
    results = []
    horizons = [6, 12, 24]
    for i, h in enumerate(horizons):
        rmse = np.sqrt(mean_squared_error(y_reg_val.iloc[:, i], preds_reg[:, i]))
        acc = accuracy_score(y_cls_val.iloc[:, i], (preds_cls[:, i] > 0.5).astype(int))
        results.append((h, rmse, acc))

    # =========================================
    # SAVE REPORT (TXT)
    # =========================================
    report_path = OUT_DIR / "training_report.txt"
    with open(report_path, "w") as f:
        f.write(f"{SYMBOL} Phase6 Multi Training Report\n")
        f.write("=" * 30 + "\n")
        for h, rmse, acc in results:
            f.write(f"{h}h: RMSE={rmse:.6f}, DIR_ACC={acc:.4f}\n")
        f.write("\nTraining complete.\n")

    print(f"\n✅ Report saved to {report_path}")
    for h, rmse, acc in results:
        print(f"{h}h: RMSE={rmse:.6f}, DIR_ACC={acc:.4f}")

# =========================================
# RUN
# =========================================
if __name__ == "__main__":
    try:
        run_training()
    except Exception as e:
        print("❌ Error during training:")
        traceback.print_exc()
