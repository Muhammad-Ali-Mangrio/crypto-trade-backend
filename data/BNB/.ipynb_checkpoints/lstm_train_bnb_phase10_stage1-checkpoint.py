# data/BinanceCoin/lstm_train_bnb_phase10_stage1.py
"""
Stage-1 trainer for BNB 1-hour direction (specialized).
Saves:
  models/BNBUSDT/BNBUSDT_phase7_stage1_best/best_model.h5
  models/BNBUSDT/BNBUSDT_phase7_stage1_best/scaler_and_cols.pkl
  models/BNBUSDT/BNBUSDT_phase7_stage1_best/training_history.csv
  models/BNBUSDT/BNBUSDT_phase7_stage1_best/training_report.txt
Notes:
 - Uses StandardScaler
 - Uses class weights computed from training labels to help direction accuracy
 - CPU friendly GRU stack
"""
import os, traceback
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, mean_squared_error
from collections import Counter

# Config
DATA_FILE = Path("datasets/processed/BNBUSDT/processed_phase10/BNBUSDT_phase10.parquet")
OUT_DIR = Path("models/BNBUSDT/BNBUSDT_phase7_stage1_best")
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEQ_LEN = int(os.environ.get("SEQ_LEN", 32))
BATCH = int(os.environ.get("BATCH", 8))
UNITS1 = int(os.environ.get("UNITS1", 48))
UNITS2 = int(os.environ.get("UNITS2", 24))
EPOCHS = int(os.environ.get("EPOCHS", 40))
HORIZON = "1h"

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

def load_df():
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"{DATA_FILE} missing. Run create_features_bnb_phase10.py first.")
    return pd.read_parquet(DATA_FILE)

def prepare_xy(df, seq_len=SEQ_LEN):
    # drop timestamps
    tscols = [c for c in df.columns if "timestamp" in c.lower() or "open_time" in c.lower() or c.lower()=="date"]
    df_num = df.drop(columns=tscols, errors="ignore").copy()
    tgt_pct = f"target_pct_{HORIZON}"
    tgt_dir = f"dir_{HORIZON}"
    if tgt_pct not in df_num.columns or tgt_dir not in df_num.columns:
        raise RuntimeError(f"Missing {tgt_pct} or {tgt_dir} in dataset")

    feature_cols = [c for c in df_num.columns if c not in (tgt_pct, tgt_dir)]
    X_all = df_num[feature_cols].astype(np.float32).values
    y_reg_all = df_num[[tgt_pct]].astype(np.float32).values.flatten()
    y_dir_all = df_num[[tgt_dir]].astype(np.int32).values.flatten()

    if len(X_all) <= seq_len:
        return None, None, None, None, None

    scaler = StandardScaler()
    Xs_all = scaler.fit_transform(X_all).astype(np.float32)

    X_seq, y_reg, y_dir = [], [], []
    for i in range(len(Xs_all) - seq_len):
        X_seq.append(Xs_all[i:i+seq_len])
        y_reg.append(y_reg_all[i+seq_len])
        y_dir.append(y_dir_all[i+seq_len])

    X_seq = np.array(X_seq, dtype=np.float32)
    y_reg = np.array(y_reg, dtype=np.float32)
    y_dir = np.array(y_dir, dtype=np.int32)

    return X_seq, y_reg, y_dir, scaler, feature_cols

def build_model(n_features):
    inp = tf.keras.Input(shape=(None, n_features))
    x = tf.keras.layers.GRU(UNITS1, return_sequences=True, activation="tanh")(inp)
    x = tf.keras.layers.Dropout(0.18)(x)
    x = tf.keras.layers.GRU(UNITS2, activation="tanh")(x)
    x = tf.keras.layers.LayerNormalization()(x)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.12)(x)

    reg = tf.keras.layers.Dense(1, activation="linear", name="regression")(x)
    clf = tf.keras.layers.Dense(1, activation="sigmoid", name="classification")(x)

    model = tf.keras.Model(inp, [reg, clf])
    opt = tf.keras.optimizers.Adam(learning_rate=1e-4, clipnorm=1.0)
    model.compile(optimizer=opt,
                  loss={"regression":"mse", "classification":"binary_crossentropy"},
                  loss_weights={"regression":0.6, "classification":1.0},
                  metrics={"classification":"accuracy"})
    return model

def compute_class_weights(y):
    cnt = Counter(y.tolist())
    total = len(y)
    # weight for class = total / (num_classes * count)
    weights = {}
    for k,v in cnt.items():
        weights[k] = total / (len(cnt) * v)
    return weights

def run():
    df = load_df()
    X, yreg, ydir, scaler, feature_cols = prepare_xy(df)
    if X is None:
        raise RuntimeError("Not enough rows to form sequences. Reduce SEQ_LEN or create more data.")
    n = len(X)
    split = int(0.85 * n)
    Xtr, Xv = X[:split], X[split:]
    ytr_reg, yv_reg = yreg[:split], yreg[split:]
    ytr_dir, yv_dir = ydir[:split], ydir[split:]

    print("Shapes ->", Xtr.shape, Xv.shape)
    # compute class weights
    class_weights = compute_class_weights(ytr_dir)
    # model
    model = build_model(X.shape[2])
    ckpt = OUT_DIR / "best_model.h5"
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(str(ckpt), monitor="val_loss", save_best_only=True, verbose=1),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1),
    ]
    train_ds = tf.data.Dataset.from_tensor_slices((Xtr, {"regression": ytr_reg, "classification": ytr_dir})).shuffle(2000).batch(BATCH).prefetch(tf.data.AUTOTUNE)
    val_ds = tf.data.Dataset.from_tensor_slices((Xv, {"regression": yv_reg, "classification": yv_dir})).batch(BATCH).prefetch(tf.data.AUTOTUNE)

    # Keras supports class_weight only for single-output classification; since we have multi-output we will pass sample_weight for classification via a custom training loop is complex.
    # Simpler approach here: compute sample weights manually and pass as sample_weight dict per epoch via generator.
    # Build numpy arrays for sample weights (1D) for classification task.
    sample_weight_clf = np.array([class_weights[int(lb)] for lb in ytr_dir], dtype=np.float32)

    # We'll use a basic generator for training that provides sample_weight for classification.
    train_ds_with_sw = tf.data.Dataset.from_tensor_slices((
        Xtr,
        {"regression": ytr_reg, "classification": ytr_dir},
        {"regression": np.ones_like(ytr_reg, dtype=np.float32), "classification": sample_weight_clf}
    )).shuffle(2000).batch(BATCH).prefetch(tf.data.AUTOTUNE)

    # Fit using sample_weight argument by mapping to (x, y, sample_weight)
    hist = model.fit(train_ds_with_sw, validation_data=val_ds, epochs=EPOCHS, callbacks=callbacks, verbose=1)

    joblib.dump({"scaler": scaler, "feature_cols": feature_cols, "seq_len": SEQ_LEN}, OUT_DIR / "scaler_and_cols.pkl")
    pd.DataFrame(hist.history).to_csv(OUT_DIR / "training_history.csv", index=False)

    # evaluate using best
    best = tf.keras.models.load_model(str(ckpt))
    preds = best.predict(Xv, verbose=0)
    pred_reg = preds[0].flatten()
    pred_clf = preds[1].flatten()
    rmse = mean_squared_error(yv_reg, pred_reg, squared=False)
    dir_acc = accuracy_score(yv_dir, (pred_clf >= 0.5).astype(int))

    report = [
        "Stage-1 (1h) training report",
        f"Config: SEQ_LEN={SEQ_LEN}, BATCH={BATCH}, UNITS={UNITS1}/{UNITS2}, EPOCHS={EPOCHS}",
        f"Samples: total={n}, train={len(Xtr)}, val={len(Xv)}",
        f"1h RMSE_pct = {rmse:.6f}",
        f"1h DIR_ACC = {dir_acc:.4f}",
        f"Best model: {ckpt}"
    ]
    (OUT_DIR / "training_report.txt").write_text("\n".join(report))
    print("\n".join(report))

if __name__ == "__main__":
    try:
        run()
    except Exception:
        traceback.print_exc()
        raise
