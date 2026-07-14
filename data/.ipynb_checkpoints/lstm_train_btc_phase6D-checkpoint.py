# data/lstm_train_btc_phase6D.py
"""
Phase-6D trainer (BTCUSDT) — improve 1h/6h/12h/24h accuracy using:
 - longer context (SEQ_LEN default 96)
 - GRU stack + simple attention gating
 - balanced multi-task loss with emphasis on classification (direction)
 - CPU-friendly defaults and OOM fallbacks
Saves:
 - models/BTCUSDT_phase6D/best_model.h5
 - models/BTCUSDT_phase6D/scaler_and_cols.pkl
 - models/BTCUSDT_phase6D/training_history.csv
 - models/BTCUSDT_phase6D/training_report.txt
"""
from pathlib import Path
import os
import traceback
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, accuracy_score

# --- Config / paths ---
PHASE6C = Path("datasets/processed_phase6C/BTCUSDT_phase6C.parquet")
PHASE4 = Path("datasets/processed_phase4/BTCUSDT_phase4.parquet")
OUT_DIR = Path("models/BTCUSDT_phase6D")
OUT_DIR.mkdir(parents=True, exist_ok=True)

HORIZONS = ["1h", "6h", "12h", "24h"]   # skip 15m as you requested
# names used in phase files: target_pct_1h etc, dir_1h etc

# default (aim for improvement)
DEFAULT = {
    "SEQ_LEN": 96,       # 96 * 15m = 24 hours lookback (anchor 15m implied)
    "BATCH_SIZE": 4,     # small because CPU + memory
    "UNITS1": 64,
    "UNITS2": 32,
    "EPOCHS": 40,
    "LR": 2e-4,
    "LOSS_WEIGHTS": {"regression": 0.9, "classification": 1.0},
    "DROPOUT": 0.15,
    "L2": 1e-4
}

FALLBACKS = [
    # gentler fallback (reduce seq_len)
    {"SEQ_LEN": 64, "BATCH_SIZE": 4, "UNITS1": 48, "UNITS2": 24, "EPOCHS": 30, "LR": 2e-4},
    # tiny model
    {"SEQ_LEN": 32, "BATCH_SIZE": 2, "UNITS1": 32, "UNITS2": 16, "EPOCHS": 16, "LR": 5e-4},
]

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)


# --- Utilities ---
def pick_data_file():
    if PHASE6C.exists():
        return PHASE6C
    if PHASE4.exists():
        return PHASE4
    raise FileNotFoundError("No Phase-6C or Phase-4 dataset found. Run feature creation first.")


def load_df(path):
    df = pd.read_parquet(path)
    return df


def prepare_xy(df: pd.DataFrame, seq_len: int):
    # drop obvious timestamp columns
    tscols = [c for c in df.columns if "timestamp" in c.lower() or "open_time" in c.lower() or c.lower() == "date"]
    df_num = df.drop(columns=tscols, errors="ignore").copy()

    # build expected target and dir column names for HORIZONS
    target_pct_cols = [f"target_pct_{h}" for h in HORIZONS]
    dir_cols = [f"dir_{h}" for h in HORIZONS]

    missing = [c for c in target_pct_cols + dir_cols if c not in df_num.columns]
    if missing:
        raise RuntimeError("Missing required target columns: " + ", ".join(missing))

    feature_cols = [c for c in df_num.columns if c not in (target_pct_cols + dir_cols)]
    # convert to numeric (drop or coerce non-numeric)
    X_all = df_num[feature_cols].apply(pd.to_numeric, errors="coerce").fillna(method="ffill").fillna(method="bfill").values.astype(np.float32)
    Y_reg_all = df_num[target_pct_cols].astype(np.float32).values
    Y_dir_all = df_num[dir_cols].astype(np.float32).values

    # scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_all).astype(np.float32)

    # create sequences
    Xs, Yreg, Ydir = [], [], []
    n = len(X_scaled)
    if n <= seq_len:
        return None, None, None, None, None

    for i in range(n - seq_len):
        Xs.append(X_scaled[i:i + seq_len])
        Yreg.append(Y_reg_all[i + seq_len])
        Ydir.append(Y_dir_all[i + seq_len])

    Xs = np.array(Xs, dtype=np.float32)
    Yreg = np.array(Yreg, dtype=np.float32)
    Ydir = np.array(Ydir, dtype=np.float32)
    return Xs, Yreg, Ydir, scaler, feature_cols


# --- Model building: GRU + simple attention gating ---
def build_model(n_features, n_horizons, units1, units2, dropout=0.15, l2_reg=1e-4):
    L2 = tf.keras.regularizers.l2(l2_reg) if l2_reg else None
    inp = tf.keras.Input(shape=(None, n_features), name="input_seq")

    x = tf.keras.layers.GRU(units1, return_sequences=True, kernel_regularizer=L2)(inp)
    x = tf.keras.layers.Dropout(dropout)(x)
    x = tf.keras.layers.GRU(units2, return_sequences=True, kernel_regularizer=L2)(x)
    x = tf.keras.layers.Dropout(dropout)(x)

    # attention gating: compute attention weights over time using dense -> softmax
    # context vector = sum(attention * sequence)
    attn_scores = tf.keras.layers.Dense(1, activation="tanh")(x)   # (batch, seq, 1)
    attn_scores = tf.keras.layers.Flatten()(attn_scores)          # (batch, seq)
    attn_weights = tf.keras.layers.Activation("softmax", name="attn_weights")(attn_scores)  # (batch, seq)
    attn_weights = tf.keras.layers.RepeatVector(units2)(attn_weights)  # (units2, seq)
    attn_weights = tf.keras.layers.Permute([2,1])(attn_weights)  # (batch, seq, units2)

    # reduce x to last-step dense representation
    # project sequence features to same dim as units2 for multiplicative attention
    proj = tf.keras.layers.Dense(units2, activation="tanh", kernel_regularizer=L2)(x)  # (batch, seq, units2)
    gated = tf.keras.layers.Multiply()([proj, attn_weights])  # (batch, seq, units2)
    context = tf.keras.layers.GlobalAveragePooling1D()(gated)  # (batch, units2)

    # combine context with simple last hidden
    last_hidden = tf.keras.layers.GlobalAveragePooling1D()(x)
    merged = tf.keras.layers.concatenate([context, last_hidden])
    merged = tf.keras.layers.Dense(128, activation="relu", kernel_regularizer=L2)(merged)
    merged = tf.keras.layers.Dropout(0.18)(merged)

    reg_out = tf.keras.layers.Dense(n_horizons, activation="linear", name="regression")(merged)
    clf_out = tf.keras.layers.Dense(n_horizons, activation="sigmoid", name="classification")(merged)

    model = tf.keras.Model(inputs=inp, outputs=[reg_out, clf_out])
    return model


# --- Evaluate helpers ---
def evaluate_model(model, X_val, yv_reg, yv_dir):
    preds = model.predict(X_val, verbose=0)
    pred_reg = preds[0]
    pred_clf = preds[1]
    rmse_list = []
    dir_acc_list = []
    for i in range(len(HORIZONS)):
        rmse = mean_squared_error(yv_reg[:, i], pred_reg[:, i], squared=False)
        dir_acc = accuracy_score(yv_dir[:, i], (pred_clf[:, i] >= 0.5).astype(int))
        rmse_list.append(rmse)
        dir_acc_list.append(dir_acc)
    return rmse_list, dir_acc_list


# --- Training runner with fallback attempts ---
def run_training(cfg):
    seq_len = int(cfg["SEQ_LEN"])
    batch_size = int(cfg["BATCH_SIZE"])
    units1 = int(cfg["UNITS1"])
    units2 = int(cfg["UNITS2"])
    epochs = int(cfg["EPOCHS"])
    lr = float(cfg.get("LR", DEFAULT["LR"]))
    loss_weights = cfg.get("LOSS_WEIGHTS", DEFAULT["LOSS_WEIGHTS"])
    dropout = float(cfg.get("DROPOUT", DEFAULT["DROPOUT"]))
    l2 = float(cfg.get("L2", DEFAULT["L2"]))

    print(f"\n📌 Training config: SEQ_LEN={seq_len}, BATCH={batch_size}, UNITS={units1}/{units2}, EPOCHS={epochs}, LR={lr}")
    data_file = pick_data_file()
    df = load_df(data_file)

    X, Yreg, Ydir, scaler, feature_cols = prepare_xy(df, seq_len)
    if X is None:
        raise RuntimeError(f"Not enough data for seq_len={seq_len} (need more rows).")

    n = len(X)
    split_idx = int((1 - 0.15) * n)
    Xtr, Xv = X[:split_idx], X[split_idx:]
    ytr_reg, yv_reg = Yreg[:split_idx], Yreg[split_idx:]
    ytr_dir, yv_dir = Ydir[:split_idx], Ydir[split_idx:]

    print(f"Data shapes -> Xtr: {Xtr.shape}, Xv: {Xv.shape}")

    # tf.data pipeline
    train_ds = tf.data.Dataset.from_tensor_slices((Xtr, {"regression": ytr_reg, "classification": ytr_dir}))
    train_ds = train_ds.shuffle(buffer_size=min(2000, len(Xtr))).batch(batch_size).prefetch(tf.data.AUTOTUNE)
    val_ds = tf.data.Dataset.from_tensor_slices((Xv, {"regression": yv_reg, "classification": yv_dir})).batch(batch_size).prefetch(tf.data.AUTOTUNE)

    # build model
    model = build_model(X.shape[2], len(HORIZONS), units1, units2, dropout=dropout, l2_reg=l2)
    opt = tf.keras.optimizers.Adam(learning_rate=lr, clipnorm=1.0)
    model.compile(optimizer=opt,
                  loss={"regression": "mse", "classification": "binary_crossentropy"},
                  loss_weights=loss_weights,
                  metrics={"classification": "accuracy"})

    ckpt = OUT_DIR / "best_model.h5"
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(str(ckpt), monitor="val_loss", save_best_only=True, verbose=1),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1)
    ]

    # fit
    hist = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks, verbose=1)

    # save scaler and meta
    joblib.dump({"scaler": scaler, "feature_cols": feature_cols, "seq_len": seq_len, "horizons": HORIZONS}, OUT_DIR / "scaler_and_cols.pkl")
    pd.DataFrame(hist.history).to_csv(OUT_DIR / "training_history.csv", index=False)

    # load best model for evaluation
    best = tf.keras.models.load_model(str(ckpt))
    rmse_list, dir_acc_list = evaluate_model(best, Xv, yv_reg, yv_dir)

    # training report
    lines = []
    lines.append("Phase-6D training report")
    lines.append(f"Config: SEQ_LEN={seq_len}, BATCH={batch_size}, UNITS={units1}/{units2}, EPOCHS={epochs}")
    lines.append(f"Data samples: total_seq={n}, train={len(Xtr)}, val={len(Xv)}")
    lines.append("")
    lines.append("Per-horizon validation metrics:")
    for i, h in enumerate(HORIZONS):
        lines.append(f"{h}: RMSE = {rmse_list[i]:.6f}, DIR_ACC = {dir_acc_list[i]:.4f}")
    lines.append("")
    lines.append(f"Best model saved: {ckpt}")

    (OUT_DIR / "training_report.txt").write_text("\n".join(lines))
    print("\n✅ Training finished. Report:")
    print("\n".join(lines))


def try_with_fallbacks():
    # try default then fallbacks on OOM or failure
    try:
        run_training(DEFAULT)
        return
    except tf.errors.ResourceExhaustedError as e:
        print("OOM on DEFAULT config — will fallback. Error:\n", str(e))
        traceback.print_exc()
    except Exception as e:
        print("Failed on DEFAULT (non-OOM). Error:")
        traceback.print_exc()
        return

    for idx, cfg in enumerate(FALLBACKS, start=1):
        try:
            print(f"\n--- Trying fallback {idx} ---")
            # merge with defaults for any missing keys
            merged = DEFAULT.copy()
            merged.update(cfg)
            run_training(merged)
            return
        except tf.errors.ResourceExhaustedError as e:
            print(f"OOM on fallback {idx} — continuing. Error:\n", str(e))
            traceback.print_exc()
        except Exception:
            print(f"Failed fallback {idx} (non-OOM).")
            traceback.print_exc()
            return

    print("All attempts failed. Recommend: reduce SEQ_LEN further, reduce BATCH_SIZE, or use a machine with more RAM.")


if __name__ == "__main__":
    try_with_fallbacks()
