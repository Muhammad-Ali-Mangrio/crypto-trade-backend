"""
Train hybrid LSTM-Attention model for 1h BTCUSDT prediction
- Predicts both direction (classification) and % change (regression)
"""

import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, optimizers
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler

# ============================================================
# 1️⃣ Configuration
# ============================================================
SEQ_LEN = 64
BATCH_SIZE = 16
EPOCHS = 50
LR = 1e-4
DATA_PATH = Path("datasets/processed_1h/BTCUSDT_1h_features.csv")
MODEL_DIR = Path("models/BTCUSDT_1h_hybrid")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# 2️⃣ Data Loading and Preprocessing
# ============================================================
def load_data():
    df = pd.read_csv(DATA_PATH)
    df = df.dropna().reset_index(drop=True)
    features = [
        "open", "high", "low", "close", "volume", "trades", "openInterest",
        "ema_8", "ema_21", "rsi_14", "atr_14", "macd", "macd_signal",
        "macd_diff", "obv", "vol_roc_5"
    ]

    X = df[features].values
    y_cls = df["dir_1h"].values
    y_reg = df["target_pct_1h"].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_seq, y_cls_seq, y_reg_seq = [], [], []
    for i in range(len(X_scaled) - SEQ_LEN):
        X_seq.append(X_scaled[i:i + SEQ_LEN])
        y_cls_seq.append(y_cls[i + SEQ_LEN])
        y_reg_seq.append(y_reg[i + SEQ_LEN])

    X_seq = np.array(X_seq)
    y_cls_seq = np.array(y_cls_seq)
    y_reg_seq = np.array(y_reg_seq)

    print(f"✅ Loaded data: {X_seq.shape}, cls={y_cls_seq.shape}, reg={y_reg_seq.shape}")
    return X_seq, y_cls_seq, y_reg_seq

# ============================================================
# 3️⃣ Custom Components
# ============================================================
class SimpleAttention(layers.Layer):
    def __init__(self, units):
        super(SimpleAttention, self).__init__()
        self.W = layers.Dense(units)
        self.V = layers.Dense(1)

    def call(self, values):
        score = tf.nn.tanh(self.W(values))
        attention_weights = tf.nn.softmax(self.V(score), axis=1)
        context_vector = attention_weights * values
        return tf.reduce_sum(context_vector, axis=1)

# ✅ Fixed focal loss
def binary_focal_loss(gamma=2., alpha=.25):
    def loss(y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)  # ✅ fix dtype mismatch
        epsilon = tf.keras.backend.epsilon()
        y_pred = tf.clip_by_value(y_pred, epsilon, 1. - epsilon)
        cross_entropy = -y_true * tf.math.log(y_pred) - (1 - y_true) * tf.math.log(1 - y_pred)
        weight = alpha * tf.math.pow(1 - y_pred, gamma) * y_true + \
                 (1 - alpha) * tf.math.pow(y_pred, gamma) * (1 - y_true)
        return tf.reduce_mean(weight * cross_entropy)
    return loss

# ============================================================
# 4️⃣ Model Definition
# ============================================================
def build_model(input_shape):
    inp = layers.Input(shape=input_shape)
    x = layers.LSTM(128, return_sequences=True)(inp)
    x = layers.Dropout(0.2)(x)
    x = layers.LSTM(64, return_sequences=True)(x)
    x = layers.Dropout(0.2)(x)
    x = SimpleAttention(64)(x)
    x = layers.Dense(64, activation="relu")(x)

    out_cls = layers.Dense(1, activation="sigmoid", name="classification")(x)
    out_reg = layers.Dense(1, activation="linear", name="regression")(x)

    model = models.Model(inputs=inp, outputs=[out_cls, out_reg])
    model.compile(
        optimizer=optimizers.Adam(LR),
        loss={
            "classification": binary_focal_loss(),
            "regression": "mse"
        },
        loss_weights={"classification": 1.0, "regression": 0.5},
        metrics={"classification": "accuracy"}
    )
    return model

# ============================================================
# 5️⃣ Train & Evaluate
# ============================================================
def train():
    X, y_cls, y_reg = load_data()

    n = int(0.9 * len(X))
    X_train, X_val = X[:n], X[n:]
    y_cls_train, y_cls_val = y_cls[:n], y_cls[n:]
    y_reg_train, y_reg_val = y_reg[:n], y_reg[n:]

    model = build_model((SEQ_LEN, X.shape[2]))

    ckpt_path = str(MODEL_DIR / "best_model.keras")  # ✅ fixed WindowsPath issue
    ckpt = callbacks.ModelCheckpoint(
        filepath=ckpt_path,
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    )

    early = callbacks.EarlyStopping(patience=8, restore_best_weights=True, monitor="val_loss")
    reduce_lr = callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3)

    hist = model.fit(
        X_train, {"classification": y_cls_train, "regression": y_reg_train},
        validation_data=(X_val, {"classification": y_cls_val, "regression": y_reg_val}),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[ckpt, early, reduce_lr],
        verbose=1
    )

    print(f"✅ Training complete. Best model saved at: {ckpt_path}")

    best = tf.keras.models.load_model(
        ckpt_path,
        custom_objects={
            "SimpleAttention": SimpleAttention,
            "loss": binary_focal_loss()
        }
    )

    preds_cls, preds_reg = best.predict(X_val)
    preds_cls = (preds_cls > 0.5).astype(int)

    rmse = np.sqrt(np.mean((preds_reg.flatten() - y_reg_val) ** 2))
    acc = np.mean(preds_cls.flatten() == y_cls_val)

    print("\n📈 Validation Metrics:")
    print(f"RMSE: {rmse:.6f}")
    print(f"Direction Accuracy: {acc:.4f}")

    print(f"\n✅ All artifacts saved to: {MODEL_DIR}")

# ============================================================
# 6️⃣ Main
# ============================================================
if __name__ == "__main__":
    train()
