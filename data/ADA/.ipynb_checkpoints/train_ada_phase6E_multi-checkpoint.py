"""
Phase 6E Multi-Task Model — Enhanced for 6h Accuracy
----------------------------------------------------
Includes:
 - Weighted loss (boosts 6h classification)
 - Noise + dropout + L2 regularization
 - Leakage prevention (time split + gap)
 - Report + scaler saving
"""

import os
import traceback
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers
import joblib

# =========================================
# CONFIG
# =========================================
SYMBOL = "ADAUSDT"
DATA_FILE = Path(f"datasets/processed/{SYMBOL}/processed_phase4/{SYMBOL}_phase4.parquet")
OUT_DIR = Path(f"models/{SYMBOL}/{SYMBOL}_phase6E_multi")
OUT_DIR.mkdir(parents=True, exist_ok=True)

HORIZONS = [6, 12, 24]
REG_TARGETS = [f"target_pct_{h}h" for h in HORIZONS]
CLS_TARGETS = [f"dir_{h}h" for h in HORIZONS]

# =========================================
# DATA LOADING (Leakage-Safe)
# =========================================
def load_data():
    print(f"📦 Loading {SYMBOL} ...")
    df = pd.read_parquet(DATA_FILE)

    # Light smoothing to reduce 6h label noise
    if "dir_6h" in df.columns:
        df["dir_6h"] = df["dir_6h"].rolling(3, min_periods=1).mean().round().astype(int)

    drop_cols = [
        "15m_timestamp", "1m_timestamp", "1h_timestamp", "4h_timestamp", "1d_timestamp"
    ] + REG_TARGETS + CLS_TARGETS

    X = df.drop(columns=drop_cols, errors="ignore")
    y_reg = df[REG_TARGETS]
    y_cls = df[CLS_TARGETS]

    # Safe time-based split
    total_len = len(df)
    train_end = int(total_len * 0.85)
    gap = 200
    val_start = train_end + gap

    X_train, X_val = X.iloc[:train_end], X.iloc[val_start:]
    y_reg_train, y_reg_val = y_reg.iloc[:train_end], y_reg.iloc[val_start:]
    y_cls_train, y_cls_val = y_cls.iloc[:train_end], y_cls.iloc[val_start:]

    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    joblib.dump(
        {"scaler": scaler, "feature_cols": X.columns.tolist()},
        OUT_DIR / "scaler_and_cols.pkl"
    )

    print(f"✅ Data ready: Train={X_train_scaled.shape}, Val={X_val_scaled.shape}")
    return X_train_scaled, X_val_scaled, y_reg_train, y_reg_val, y_cls_train, y_cls_val

# =========================================
# MODEL ARCHITECTURE
# =========================================
def build_model(input_dim):
    inputs = keras.Input(shape=(input_dim,))
    x = layers.GaussianNoise(0.015)(inputs)
    x = layers.Dense(320, activation="relu", kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.Dropout(0.35)(x)
    x = layers.Dense(160, activation="relu")(x)
    x = layers.Dropout(0.35)(x)
    x = layers.Dense(80, activation="relu")(x)

    reg_outputs = [layers.Dense(1, name=f"regression_{h}h")(x) for h in HORIZONS]
    cls_outputs = [layers.Dense(1, activation="sigmoid", name=f"classification_{h}h")(x) for h in HORIZONS]

    model = keras.Model(inputs=inputs, outputs=reg_outputs + cls_outputs)

    # Weighted loss — emphasize 6h classification
    losses = {
        "regression_6h": "mse",
        "regression_12h": "mse",
        "regression_24h": "mse",
        "classification_6h": "binary_crossentropy",
        "classification_12h": "binary_crossentropy",
        "classification_24h": "binary_crossentropy"
    }

    loss_weights = {
        "regression_6h": 0.7,
        "regression_12h": 0.5,
        "regression_24h": 0.5,
        "classification_6h": 1.7,   # 👈 boost short-term direction learning
        "classification_12h": 1.0,
        "classification_24h": 1.0
    }

    metrics = {f"classification_{h}h": "accuracy" for h in HORIZONS}

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-4),
        loss=losses,
        loss_weights=loss_weights,
        metrics=metrics
    )
    return model

# =========================================
# TRAIN FUNCTION
# =========================================
def run_training():
    X_train, X_val, y_reg_train, y_reg_val, y_cls_train, y_cls_val = load_data()
    model = build_model(X_train.shape[1])
    model.summary()

    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=8, min_lr=1e-6, verbose=1),
        keras.callbacks.ModelCheckpoint(str(OUT_DIR / "best_model.h5"), monitor="val_loss", save_best_only=True)
    ]

    history = model.fit(
        X_train,
        [y_reg_train.iloc[:, i] for i in range(3)] + [y_cls_train.iloc[:, i] for i in range(3)],
        validation_data=(X_val, [y_reg_val.iloc[:, i] for i in range(3)] + [y_cls_val.iloc[:, i] for i in range(3)]),
        epochs=120,
        batch_size=64,
        verbose=1,
        callbacks=callbacks
    )

    # Save training history
    pd.DataFrame(history.history).to_csv(OUT_DIR / "training_history.csv", index=False)

    # =========================================
    # EVALUATION
    # =========================================
    print("\n🔍 Evaluating best model...")
    best = keras.models.load_model(str(OUT_DIR / "best_model.h5"), compile=True)
    preds = best.predict(X_val, verbose=1)

    preds_reg = np.array(preds[:3]).squeeze().T
    preds_cls = np.array(preds[3:]).squeeze().T

    from sklearn.metrics import mean_squared_error, accuracy_score
    results = []
    for i, h in enumerate(HORIZONS):
        rmse = np.sqrt(mean_squared_error(y_reg_val.iloc[:, i], preds_reg[:, i]))
        acc = accuracy_score(y_cls_val.iloc[:, i], (preds_cls[:, i] > 0.5).astype(int))
        results.append((h, rmse, acc))

    report_path = OUT_DIR / "training_report.txt"
    with open(report_path, "w") as f:
        f.write(f"{SYMBOL} Phase6E Multi Report\n")
        f.write("=" * 40 + "\n")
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
