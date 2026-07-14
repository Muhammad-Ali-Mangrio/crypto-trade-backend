# data/lstm_train_btc.py

import os
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout, Bidirectional, Conv1D, GRU
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping

PROC = Path("datasets/processed")
MODELDIR = Path("models/BTCUSDT_phase1")
MODELDIR.mkdir(parents=True, exist_ok=True)

SEQ = 64
TF = "15m"
HORIZONS = ["15m","1h","6h","12h","24h"]

def load_data():
    df = pd.read_parquet(PROC / "BTCUSDT_phase1.parquet")
    y = df[[f"target_{h}" for h in HORIZONS]].values
    X = df.filter(regex="_open|_high|_low|_close|_volume").values
    return X, y

def windowize(X, y):
    xs, ys = [], []
    for i in range(len(X) - SEQ):
        xs.append(X[i:i+SEQ])
        ys.append(y[i+SEQ])
    return np.array(xs), np.array(ys)

def build_model(n_features):
    inp = Input((SEQ, n_features))
    x = Conv1D(32, 3, activation="relu", padding="same")(inp)
    x = Bidirectional(LSTM(64))(x)
    x = Dropout(0.3)(x)
    out = Dense(len(HORIZONS))(x)
    model = Model(inp, out)
    model.compile(optimizer="adam", loss="mse")
    return model

if __name__ == "__main__":
    X, y = load_data()
    scaler = StandardScaler()
    X = scaler.fit_transform(X).reshape(len(X), -1, X.shape[1])
    joblib.dump(scaler, MODELDIR / "scaler.pkl")

    Xw, yw = windowize(X, y)
    split = int(len(Xw)*0.85)
    Xtr, Xv = Xw[:split], Xw[split:]
    ytr, yv = yw[:split], yw[split:]

    model = build_model(X.shape[2])
    ckpt = str(MODELDIR / "best_model.h5")
    cb = [
        ModelCheckpoint(ckpt, save_best_only=True, monitor="val_loss", verbose=1),
        EarlyStopping(patience=7, restore_best_weights=True)
    ]

    hist = model.fit(Xtr, ytr, validation_data=(Xv, yv),
                     epochs=50, batch_size=8, verbose=1, callbacks=cb)

    pd.DataFrame(hist.history).to_csv(MODELDIR / "training_report.csv")
    print("\n✅ Training finished. Model saved!")
