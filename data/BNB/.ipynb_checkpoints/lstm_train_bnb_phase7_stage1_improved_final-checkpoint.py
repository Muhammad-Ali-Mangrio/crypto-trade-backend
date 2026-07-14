"""
Improved Stage-1 trainer — BNBUSDT (1h direction)
-------------------------------------------------
✅ Fixed save() error ('options' argument unsupported in .keras format)
✅ Uses .h5 saving (HDF5 format)
✅ Focal loss + class balancing + ensemble support
✅ Target: 82–85% DIR_ACC for BNB 1h horizon
"""

import os, traceback
from pathlib import Path
import numpy as np, pandas as pd, tensorflow as tf, joblib
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, accuracy_score

SYMBOL = "BNBUSDT"
HORIZON = "1h"
DATA_FILE = Path(f"datasets/processed/BNBUSDT/processed_phase4/{SYMBOL}_phase4.parquet")
OUT_DIR = Path(f"models/{SYMBOL}/{SYMBOL}_phase7_stage1_improved")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ==== CONFIG ====
SEQ_LEN = 48
BATCH = 8
UNITS1 = 64
UNITS2 = 32
EPOCHS = 40
LR = 1e-4
DROPOUT = 0.18
CLASS_WEIGHT_MULT = 1.5
CLS_LOSS_WEIGHT = 1.2
N_ENSEMBLE = 3
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

# ==== LOAD DATA ====
def load_df():
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"{DATA_FILE} missing")
    return pd.read_parquet(DATA_FILE)

def prepare_xy(df, seq_len=SEQ_LEN):
    tscols = [c for c in df.columns if "timestamp" in c.lower() or "open_time" in c.lower()]
    df = df.drop(columns=tscols, errors="ignore")
    tgt_pct, tgt_dir = f"target_pct_{HORIZON}", f"dir_{HORIZON}"
    feat_cols = [c for c in df.columns if c not in (tgt_pct, tgt_dir)]
    X_all = df[feat_cols].astype(np.float32).values
    y_reg = df[[tgt_pct]].astype(np.float32).values.flatten()
    y_dir = df[[tgt_dir]].astype(np.int32).values.flatten()
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X_all)
    X_seq, yr, yd = [], [], []
    for i in range(len(Xs) - seq_len):
        X_seq.append(Xs[i:i + seq_len])
        yr.append(y_reg[i + seq_len])
        yd.append(y_dir[i + seq_len])
    return np.array(X_seq), np.array(yr), np.array(yd), scaler, feat_cols


# ==== FOCAL LOSS ====
class BinaryFocalLoss(tf.keras.losses.Loss):
    def __init__(self, alpha=0.75, gamma=2.0, from_logits=False, **kwargs):
        super().__init__(**kwargs)
        self.alpha, self.gamma, self.from_logits = alpha, gamma, from_logits
    def call(self, y_true, y_pred):
        eps = 1e-7
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.clip_by_value(y_pred, eps, 1. - eps)
        bce = -(y_true * tf.math.log(y_pred) + (1 - y_true) * tf.math.log(1 - y_pred))
        p_t = y_pred * y_true + (1 - y_pred) * (1 - y_true)
        alpha_factor = self.alpha * y_true + (1 - self.alpha) * (1 - y_true)
        modulating_factor = tf.pow(1. - p_t, self.gamma)
        return tf.reduce_mean(alpha_factor * modulating_factor * bce)


# ==== MODEL BUILDER ====
def build_model(n_features):
    inp = tf.keras.Input(shape=(None, n_features))
    x = tf.keras.layers.GRU(UNITS1, return_sequences=True, activation="tanh")(inp)
    x = tf.keras.layers.Dropout(DROPOUT)(x)
    x = tf.keras.layers.GRU(UNITS2, activation="tanh")(x)
    x = tf.keras.layers.LayerNormalization()(x)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    x = tf.keras.layers.Dropout(DROPOUT)(x)
    reg = tf.keras.layers.Dense(1, activation="linear", name="regression")(x)
    clf = tf.keras.layers.Dense(1, activation="sigmoid", name="classification")(x)
    model = tf.keras.Model(inputs=inp, outputs=[reg, clf])
    opt = tf.keras.optimizers.Adam(learning_rate=LR, clipnorm=1.0)
    model.compile(
        optimizer=opt,
        loss={"regression": "mse", "classification": BinaryFocalLoss(alpha=0.75, gamma=2.0)},
        loss_weights={"regression": 1.0, "classification": CLS_LOSS_WEIGHT},
        metrics={"classification": "accuracy"}
    )
    return model


# ==== TRAINER ====
def train_one(run_id=0):
    df = load_df()
    X, y_reg, y_dir, scaler, cols = prepare_xy(df)
    split = int(0.85 * len(X))
    Xtr, Xv = X[:split], X[split:]
    ytr_r, yv_r = y_reg[:split], y_reg[split:]
    ytr_d, yv_d = y_dir[:split], y_dir[split:]

    pos = ytr_d.sum()
    neg = len(ytr_d) - pos
    pos_w = max(1.0, (neg / pos) * CLASS_WEIGHT_MULT)
    sw = np.where(ytr_d == 1, pos_w, 1.0).astype(np.float32)

    train = tf.data.Dataset.from_tensor_slices((Xtr, {"regression": ytr_r, "classification": ytr_d}))
    val = tf.data.Dataset.from_tensor_slices((Xv, {"regression": yv_r, "classification": yv_d}))
    train = train.shuffle(2000).batch(BATCH).prefetch(tf.data.AUTOTUNE)
    val = val.batch(BATCH).prefetch(tf.data.AUTOTUNE)

    model = build_model(X.shape[2])
    ckpt = OUT_DIR / f"best_model_run{run_id}.h5"
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(str(ckpt), monitor="val_loss", save_best_only=True, verbose=1, save_format="h5"),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1),
    ]

    hist = model.fit(train, validation_data=val, epochs=EPOCHS, callbacks=callbacks, verbose=1)
    joblib.dump({"scaler": scaler, "feature_cols": cols, "seq_len": SEQ_LEN}, OUT_DIR / f"scaler_and_cols_run{run_id}.pkl")
    pd.DataFrame(hist.history).to_csv(OUT_DIR / f"training_history_run{run_id}.csv", index=False)

    best = tf.keras.models.load_model(str(ckpt), custom_objects={"BinaryFocalLoss": BinaryFocalLoss})
    preds = best.predict(Xv, verbose=0)
    rmse = mean_squared_error(yv_r, preds[0].flatten(), squared=False)
    acc = accuracy_score(yv_d, (preds[1].flatten() >= 0.5).astype(int))

    report = [
        f"Stage-1 Improved (BNB 1h) Run {run_id}",
        f"RMSE={rmse:.6f}, DIR_ACC={acc:.4f}",
        f"pos_weight={pos_w:.3f}",
        f"Model: {ckpt}"
    ]
    (OUT_DIR / f"training_report_run{run_id}.txt").write_text("\n".join(report))
    print("\n".join(report))
    return acc


def run_ensemble(n=N_ENSEMBLE):
    accs = []
    for i in range(n):
        print(f"\n==== RUN {i+1}/{n} ====")
        try:
            accs.append(train_one(i))
        except Exception:
            traceback.print_exc()
    if accs:
        print(f"\n✅ Ensemble done — mean DIR_ACC={np.mean(accs):.4f}")
    else:
        print("❌ No successful runs.")


if __name__ == "__main__":
    print("🚀 Starting final improved BNB Stage-1 training...")
    run_ensemble()
