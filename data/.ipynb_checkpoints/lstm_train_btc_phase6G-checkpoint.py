# data/lstm_train_btc_phase6G.py
"""
Phase-6G trainer (1h specialist ensemble)
- Loads datasets/processed_phase6G/BTCUSDT_phase6G.parquet
- Trains several GRU-based submodels (different SEQ_LENs)
- Applies class weighting / sample_weights for the classification output (1h)
- Saves models under: models/BTCUSDT_1h_specialist/model_{i}/
- Saves val predictions (probs) for stacking as numpy files
"""
import os
import traceback
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from sklearn.utils import class_weight
from sklearn.metrics import accuracy_score, mean_squared_error

# Config
DATA_FILE = Path("datasets/processed_phase6G/BTCUSDT_phase6G.parquet")
OUT_ROOT = Path("models/BTCUSDT_1h_specialist")
OUT_ROOT.mkdir(parents=True, exist_ok=True)

HORIZONS = ["1h", "6h", "12h", "24h"]
# Sub-model configs (you can adjust or add more)
SUBMODELS = [
    {"name": "model_0", "SEQ_LEN": 32, "BATCH": 8, "UNITS1": 48, "UNITS2": 24, "EPOCHS": 30},
    {"name": "model_1", "SEQ_LEN": 48, "BATCH": 8, "UNITS1": 64, "UNITS2": 32, "EPOCHS": 30},
    {"name": "model_2", "SEQ_LEN": 64, "BATCH": 4, "UNITS1": 64, "UNITS2": 32, "EPOCHS": 30},
]

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

def load_df():
    if not DATA_FILE.exists():
        raise FileNotFoundError(DATA_FILE)
    df = pd.read_parquet(DATA_FILE)
    return df

def prepare_xy(df):
    # drop timestamp-like columns
    tscols = [c for c in df.columns if "timestamp" in c.lower() or "open_time" in c.lower() or c.lower()=="date"]
    df_num = df.drop(columns=tscols, errors="ignore").copy()
    # required columns
    target_pct_cols = [f"target_pct_{h}" for h in HORIZONS]
    dir_cols = [f"dir_{h}" for h in HORIZONS]
    for c in target_pct_cols + dir_cols:
        if c not in df_num.columns:
            raise RuntimeError(f"Missing column: {c}")

    # feature columns are everything else
    feature_cols = [c for c in df_num.columns if c not in (target_pct_cols + dir_cols)]
    X_all = df_num[feature_cols].astype(np.float32).values
    Yreg_all = df_num[target_pct_cols].astype(np.float32).values
    Ydir_all = df_num[dir_cols].astype(np.float32).values
    return X_all, Yreg_all, Ydir_all, feature_cols

def make_sequences(X_all, Yreg_all, Ydir_all, seq_len):
    scaler = StandardScaler()
    Xs_scaled = scaler.fit_transform(X_all).astype(np.float32)
    n = len(Xs_scaled)
    if n <= seq_len:
        return None, None, None, None, None
    Xs, Yreg, Ydir = [], [], []
    for i in range(n - seq_len):
        Xs.append(Xs_scaled[i:i+seq_len])
        Yreg.append(Yreg_all[i+seq_len])
        Ydir.append(Ydir_all[i+seq_len])
    Xs = np.array(Xs, dtype=np.float32)
    Yreg = np.array(Yreg, dtype=np.float32)
    Ydir = np.array(Ydir, dtype=np.float32)
    return Xs, Yreg, Ydir, scaler

def build_gru(n_features, units1, units2, dropout=0.15):
    inp = tf.keras.Input(shape=(None, n_features), name="input_seq")
    x = tf.keras.layers.GRU(units1, return_sequences=True, activation="tanh")(inp)
    x = tf.keras.layers.Dropout(dropout)(x)
    x = tf.keras.layers.GRU(units2, activation="tanh")(x)
    x = tf.keras.layers.Dropout(dropout)(x)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.18)(x)
    reg_out = tf.keras.layers.Dense(len(HORIZONS), activation="linear", name="regression")(x)
    clf_out = tf.keras.layers.Dense(len(HORIZONS), activation="sigmoid", name="classification")(x)
    model = tf.keras.Model(inputs=inp, outputs=[reg_out, clf_out])
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-4),
                  loss={"regression":"mse","classification":"binary_crossentropy"},
                  loss_weights={"regression":1.0,"classification":0.9},
                  metrics={"classification":"accuracy"})
    return model

def train_submodel(cfg, X, Yreg, Ydir, feature_cols):
    name = cfg["name"]
    seq_len = int(cfg["SEQ_LEN"])
    batch = int(cfg["BATCH"])
    units1 = int(cfg["UNITS1"]); units2 = int(cfg["UNITS2"])
    epochs = int(cfg["EPOCHS"])

    out_dir = OUT_ROOT / name
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n🔧 Training {name} (SEQ={seq_len}, batch={batch}) ...")

    Xs, Yreg_seq, Ydir_seq, scaler = make_sequences(X, Yreg, Ydir, seq_len)
    if Xs is None:
        raise RuntimeError("Not enough data for seq_len " + str(seq_len))

    # time-series split
    n = len(Xs)
    split = int((1 - 0.15) * n)
    Xtr, Xv = Xs[:split], Xs[split:]
    ytr_reg, yv_reg = Yreg_seq[:split], Yreg_seq[split:]
    ytr_dir, yv_dir = Ydir_seq[:split], Ydir_seq[split:]

    print("Shapes ->", Xtr.shape, Xv.shape)

    # compute sample weights for classification using 1h label (index 0)
    idx_1h = 0  # HORIZONS[0] == '1h'
    y1 = ytr_dir[:, idx_1h]
    classes = np.unique(y1)
    cw = class_weight.compute_class_weight("balanced", classes=classes, y=y1)
    class_weight_map = {int(c): float(w) for c,w in zip(classes, cw)}
    print("Class weights (1h):", class_weight_map)
    # build sample_weight vector per training sample for the classification output
    sample_weight_clf = np.array([class_weight_map[int(label)] for label in ytr_dir[:, idx_1h]])

    # tf.data
    train_ds = tf.data.Dataset.from_tensor_slices((Xtr, {"regression": ytr_reg, "classification": ytr_dir}))
    val_ds = tf.data.Dataset.from_tensor_slices((Xv, {"regression": yv_reg, "classification": yv_dir}))
    train_ds = train_ds.shuffle(buffer_size=2000).batch(batch).prefetch(tf.data.AUTOTUNE)

    # sample_weight needs to be mapped per batch: we will pass a sample_weight array to fit()
    # prepare model
    model = build_gru(Xs.shape[2], units1, units2)
    ckpt = out_dir / "best_model.h5"
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(str(ckpt), monitor="val_loss", save_best_only=True, verbose=1),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1)
    ]

    # Fit with sample_weight for classification only. Keras expects sample_weight arguments aligned to inputs.
    # We'll pass a dict of sample_weights where classification gets an array, regression gets None.
    # BUT .fit() accepts sample_weight as array aligned to the whole dataset or per-output via a dict only for python lists.
    # Simpler: create per-sample weight combined: we will pass sample_weight as dict {"classification": sample_weight_clf}
    # and rely on Keras to broadcast for the multi-output fit when using numpy arrays (works on TF > 2.6).
    try:
        history = model.fit(
            Xtr, {"regression": ytr_reg, "classification": ytr_dir},
            validation_data=(Xv, {"regression": yv_reg, "classification": yv_dir}),
            epochs=epochs, batch_size=batch,
            sample_weight={"classification": sample_weight_clf},
            callbacks=callbacks, verbose=1
        )
    except TypeError:
        # older TF can't accept dict sample_weight with numpy arrays — fallback to no sample_weight
        print("⚠️ sample_weight dict not accepted by this TF build; retraining without sample weighting.")
        history = model.fit(
            Xtr, {"regression": ytr_reg, "classification": ytr_dir},
            validation_data=(Xv, {"regression": yv_reg, "classification": yv_dir}),
            epochs=epochs, batch_size=batch,
            callbacks=callbacks, verbose=1
        )
    except tf.errors.ResourceExhaustedError as e:
        print("OOM during fit (reducing batch / units), error:\n", e)
        raise

    # save scaler & feature cols / seq_len
    joblib.dump({"scaler": scaler, "feature_cols": feature_cols, "seq_len": seq_len}, out_dir / "scaler_and_cols.pkl")

    # Save validation predictions (for stacking)
    best = tf.keras.models.load_model(str(ckpt))
    pred_reg_val, pred_clf_val = best.predict(Xv, verbose=0)
    # store the 1h classification probabilities and reg percent for stacking
    np.save(out_dir / "val_pred_clf.npy", pred_clf_val)   # shape (n_val, n_horizons)
    np.save(out_dir / "val_pred_reg.npy", pred_reg_val)
    np.save(out_dir / "val_true_clf.npy", yv_dir)
    np.save(out_dir / "val_true_reg.npy", yv_reg)

    # compute simple metrics for this submodel
    # classification 1h accuracy:
    pred1h = (pred_clf_val[:, idx_1h] >= 0.5).astype(int)
    acc1h = accuracy_score(yv_dir[:, idx_1h], pred1h)
    rmse1h = mean_squared_error(yv_reg[:, idx_1h], pred_reg_val[:, idx_1h], squared=False)
    print(f"📊 {name} (val) -> 1h DIR_ACC: {acc1h:.4f}, 1h RMSE_pct: {rmse1h:.6f}")

    # save history & report
    pd.DataFrame(history.history).to_csv(out_dir / "training_history.csv", index=False)
    (out_dir / "report.txt").write_text(f"{name} report\n1h_ACC={acc1h:.6f}\n1h_RMSE_pct={rmse1h:.6f}\n")

    return {
        "name": name,
        "model_dir": str(out_dir),
        "val_size": Xv.shape[0],
        "val_pred_clf": np.array(pred_clf_val),
        "val_pred_reg": np.array(pred_reg_val),
        "val_true_clf": np.array(yv_dir),
        "val_true_reg": np.array(yv_reg),
    }

if __name__ == "__main__":
    print("📌 Phase-6G 1h specialist trainer")
    df = load_df()
    X_all, Yreg_all, Ydir_all, feature_cols = prepare_xy(df)

    ensemble_meta = []
    # train each submodel in SUBMODELS (we attempt and catch OOM, with small fallback)
    for cfg in SUBMODELS:
        try:
            out = train_submodel(cfg, X_all, Yreg_all, Ydir_all, feature_cols)
            ensemble_meta.append(out)
        except tf.errors.ResourceExhaustedError:
            print("OOM -> trying smaller config for", cfg["name"])
            # try smaller fallback
            cfg_small = cfg.copy()
            cfg_small["BATCH"] = max(2, cfg_small["BATCH"] // 2)
            cfg_small["UNITS1"] = max(16, cfg_small["UNITS1"] // 2)
            cfg_small["UNITS2"] = max(8, cfg_small["UNITS2"] // 2)
            try:
                out = train_submodel(cfg_small, X_all, Yreg_all, Ydir_all, feature_cols)
                ensemble_meta.append(out)
            except Exception:
                print("Fallback also failed for", cfg["name"])
        except Exception:
            print("Failed training", cfg["name"], " — see traceback")
            traceback.print_exc()

    # Save ensemble metadata summary
    joblib.dump(ensemble_meta, OUT_ROOT / "ensemble_meta.pkl")
    print("\n✅ All submodels done. Saved ensemble metadata to", OUT_ROOT / "ensemble_meta.pkl")
