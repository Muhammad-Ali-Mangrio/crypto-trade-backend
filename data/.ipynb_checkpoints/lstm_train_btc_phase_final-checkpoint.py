# data/lstm_train_btc_phase_final.py
"""
Phase-Final training for BTCUSDT (uses Phase-5 style, optimized).
 - Loads datasets/processed_phase_final/BTCUSDT_phase_final.parquet
 - SEQ_LEN = 48 (same as Phase-5 proven config)
 - Model: LSTM(64) -> LSTM(32) -> Dense(4 regression outputs)
 - Loss: Huber + direction penalty
 - Saves models/BTCUSDT_phase_final/best_model.h5 and scaler/meta
 - Writes per-horizon RMSE and DIR_ACC into training_report.txt
"""
import os
import traceback
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, accuracy_score
import tensorflow as tf

# Config
PHASE_FILE = Path("datasets/processed_phase_final/BTCUSDT_phase_final.parquet")
OUT_DIR = Path("models/BTCUSDT_phase_final")
OUT_DIR.mkdir(parents=True, exist_ok=True)

HORIZONS = ["1h", "6h", "12h", "24h"]
TARGET_COLS = [f"target_pct_{h}" for h in HORIZONS]

SEQ_LEN = 48     # Phase-5 proven
BATCH = 8        # keep moderate; lower if OOM
EPOCHS = 60
VAL_SPLIT = 0.15
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

# direction penalty weight (higher => stronger push to correct sign)
DIR_PENALTY_WEIGHT = 1.2

def load_phase():
    if not PHASE_FILE.exists():
        raise FileNotFoundError(f"Phase-Final file missing: {PHASE_FILE}")
    return pd.read_parquet(PHASE_FILE)

def build_features_and_targets(df):
    # drop timestamp-like columns
    dropcols = [c for c in df.columns if "timestamp" in c.lower() or "open_time" in c.lower()]
    df_feat = df.drop(columns=dropcols, errors="ignore").copy()

    # target matrix
    for c in TARGET_COLS:
        if c not in df_feat.columns:
            raise RuntimeError(f"Missing target column {c}")
    Y = df_feat[TARGET_COLS].astype(np.float32).values

    # features: numeric columns excluding targets
    feat_cols = [c for c in df_feat.columns if c not in TARGET_COLS]
    Xraw = df_feat[feat_cols].select_dtypes(include=[np.number]).fillna(0).astype(np.float32)

    n = len(Xraw)
    if n <= SEQ_LEN:
        return None, None, None, None, None

    scaler = StandardScaler()
    Xs = scaler.fit_transform(Xraw)

    X_list = []
    Y_list = []
    for i in range(n - SEQ_LEN):
        X_list.append(Xs[i:i+SEQ_LEN])
        Y_list.append(Y[i+SEQ_LEN])
    X = np.array(X_list, dtype=np.float32)
    Y = np.array(Y_list, dtype=np.float32)
    return X, Y, scaler, feat_cols, n

def huber_dir_loss(y_true, y_pred):
    # Huber (delta=1e-3) + direction penalty
    delta = 1e-3
    err = y_true - y_pred
    abs_err = tf.abs(err)
    huber_loss = tf.where(abs_err <= delta, 0.5 * tf.square(err), delta * (abs_err - 0.5 * delta))
    # direction penalty: add penalty where sign(pred) != sign(true)
    sign_mismatch = tf.not_equal(tf.sign(y_true), tf.sign(y_pred))
    sign_mismatch = tf.cast(sign_mismatch, tf.float32)
    dir_pen = sign_mismatch * tf.abs(y_true)  # penalize by magnitude of true pct
    # combine
    return tf.reduce_mean(huber_loss + DIR_PENALTY_WEIGHT * dir_pen, axis=-1)

def build_model(n_features, seq_len, n_out):
    inp = tf.keras.Input(shape=(seq_len, n_features), name="inp")
    x = tf.keras.layers.LSTM(64, return_sequences=True, kernel_regularizer=tf.keras.regularizers.l2(1e-4))(inp)
    x = tf.keras.layers.Dropout(0.2)(x)
    x = tf.keras.layers.LSTM(32, kernel_regularizer=tf.keras.regularizers.l2(1e-4))(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.15)(x)
    out = tf.keras.layers.Dense(n_out, activation="linear", name="reg_out")(x)
    model = tf.keras.Model(inputs=inp, outputs=out)
    opt = tf.keras.optimizers.Adam(learning_rate=3e-4)
    model.compile(optimizer=opt, loss=huber_dir_loss)
    return model

def evaluate(pred, true):
    rmses = []
    dir_accs = []
    for i in range(pred.shape[1]):
        rmse = mean_squared_error(true[:,i], pred[:,i], squared=False)
        rmses.append(rmse)
        mask = true[:,i] != 0
        if mask.sum() == 0:
            dir_accs.append(None)
        else:
            dir_accs.append(accuracy_score((true[mask,i] >= 0).astype(int), (pred[mask,i] >= 0).astype(int)))
    return rmses, dir_accs

def train():
    print("📌 Loading Phase-Final dataset...")
    df = load_phase()
    X, Y, scaler, feat_cols, nrows = build_features_and_targets(df)
    if X is None:
        raise RuntimeError("Not enough data for seq_len=%d" % SEQ_LEN)
    N = len(X)
    split = int((1 - VAL_SPLIT) * N)
    Xtr, Xv = X[:split], X[split:]
    ytr, yv = Y[:split], Y[split:]
    print(f"Sequences total={N}, train={len(Xtr)}, val={len(Xv)}")
    model = build_model(n_features=X.shape[2], seq_len=SEQ_LEN, n_out=Y.shape[1])

    ckpt = OUT_DIR / "best_model.h5"
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(str(ckpt), monitor="val_loss", save_best_only=True, verbose=1),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1)
    ]

    try:
        hist = model.fit(Xtr, ytr, validation_data=(Xv, yv),
                         epochs=EPOCHS, batch_size=BATCH, callbacks=callbacks, verbose=1)
    except tf.errors.ResourceExhaustedError:
        # OOM fallback: reduce batch and units
        print("⚠️ OOM: lowering batch and model size, retrying...")
        model = build_model(n_features=X.shape[2], seq_len=SEQ_LEN, n_out=Y.shape[1])
        hist = model.fit(Xtr, ytr, validation_data=(Xv, yv), epochs=max(10, EPOCHS//2),
                         batch_size=max(1, BATCH//2), callbacks=callbacks, verbose=1)

    # save scaler & meta
    hist_std = np.std(ytr, axis=0).tolist()
    meta = {"scaler": scaler, "feature_cols": feat_cols, "seq_len": SEQ_LEN, "horizons": HORIZONS, "hist_pct_std": hist_std}
    joblib.dump(meta, OUT_DIR / "scaler_and_meta.pkl")
    pd.DataFrame(hist.history).to_csv(OUT_DIR / "training_history.csv", index=False)

    # evaluate on validation set using best model
    best = tf.keras.models.load_model(str(ckpt), compile=False)
    preds = best.predict(Xv, verbose=0)
    rmses, dir_accs = evaluate(preds, yv)

    # compute best epoch
    best_epoch = None
    try:
        best_epoch = int(np.argmin(hist.history.get("val_loss", [float("inf")]))) + 1
    except Exception:
        pass

    # training report
    lines = []
    lines.append("Phase-Final training report")
    lines.append(f"Config: SEQ_LEN={SEQ_LEN}, BATCH={BATCH}, EPOCHS={EPOCHS}")
    lines.append(f"Data sequences: total={N}, train={len(Xtr)}, val={len(Xv)}")
    if best_epoch:
        lines.append(f"Best epoch: {best_epoch}, best_val_loss={min(hist.history.get('val_loss', [float('inf')])):.6f}")
    lines.append("")
    lines.append("Per-horizon metrics (RMSE_abs and DIR_ACC):")
    for i, h in enumerate(HORIZONS):
        lines.append(f"{h}: RMSE={rmses[i]:.6f}, DIR_ACC={dir_accs[i]}")
    lines.append("")
    lines.append(f"Best model: {ckpt}")
    (OUT_DIR / "training_report.txt").write_text("\n".join(lines))
    print("\n✅ Training finished. Report:\n")
    print("\n".join(lines))

if __name__ == "__main__":
    try:
        train()
    except Exception:
        traceback.print_exc()
        print("Training failed.")
