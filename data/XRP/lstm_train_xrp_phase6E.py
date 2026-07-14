# train_phase6E_XRPUSDT.py
"""
Phase-6E trainer for XRPUSDT (balanced GRU config tuned to improve 6h)
Saves to models/XRPUSDT/XRPUSDT_phase6E/
"""
from pathlib import Path
import json, logging, argparse
import numpy as np, pandas as pd, joblib
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, accuracy_score

COIN = "XRPUSDT"
DEFAULT_DATA = Path(f"datasets/processed/{COIN}/processed_phase4/{COIN}_phase4.parquet")
OUT_DIR = Path(f"models/{COIN}/{COIN}_phase6E")
OUT_DIR.mkdir(parents=True, exist_ok=True)

HORIZONS = ["1h","6h","12h","24h"]
HORIZON_LOSS_WEIGHTS = np.array([1.6,1.5,1.1,0.95], dtype=np.float32)

CFG = {
    "SEQ_LEN": 56,
    "BATCH": 20,
    "UNITS1": 64,
    "UNITS2": 32,
    "EPOCHS": 50,
    "LR": 9e-5,
    "PATIENCE": 8
}

SEED = 42
np.random.seed(SEED); tf.random.set_seed(SEED)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

# helpers: same as DOT file (reused functions, slightly compact)
def load_df(path): return pd.read_parquet(path) if Path(path).exists() else (_ for _ in ()).throw(FileNotFoundError(path))

def prepare_xy(df, seq_len):
    tscols = [c for c in df.columns if "timestamp" in c.lower() or "open_time" in c.lower()]
    df = df.drop(columns=tscols, errors="ignore")
    target_pct_cols = [f"target_pct_{h}" for h in HORIZONS]
    dir_cols = [f"dir_{h}" for h in HORIZONS]
    feature_cols = [c for c in df.columns if c not in (target_pct_cols + dir_cols)]
    X_all = df[feature_cols].astype(np.float32).values
    Y_reg_all = df[target_pct_cols].astype(np.float32).values
    Y_dir_all = df[dir_cols].astype(np.float32).values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_all).astype(np.float32)
    Xs, Yreg, Ydir = [], [], []
    n = len(X_scaled)
    for i in range(n-seq_len):
        Xs.append(X_scaled[i:i+seq_len])
        Yreg.append(Y_reg_all[i+seq_len])
        Ydir.append(Y_dir_all[i+seq_len])
    return np.array(Xs), np.array(Yreg), np.array(Ydir), scaler, feature_cols

def weighted_mse(weights):
    w = tf.constant(weights.reshape((1,-1)), dtype=tf.float32)
    def loss(y_true, y_pred): return tf.reduce_mean(tf.math.squared_difference(y_true,y_pred) * w)
    return loss
def weighted_bce(weights):
    w = tf.constant(weights.reshape((1,-1)), dtype=tf.float32)
    def loss(y_true, y_pred):
        eps=1e-7; y_pred=tf.clip_by_value(y_pred,eps,1-eps)
        per=-(y_true*tf.math.log(y_pred)+(1-y_true)*tf.math.log(1-y_pred))
        return tf.reduce_mean(per*w)
    return loss
def get_custom_objects(weights):
    return {"loss": weighted_mse(weights), "regression_loss": weighted_mse(weights),
            "classification_loss": weighted_bce(weights), "weighted_mse": weighted_mse(weights),
            "weighted_bce": weighted_bce(weights)}

def build_model(n_features, seq_len, units1, units2):
    inp = tf.keras.Input(shape=(seq_len, n_features))
    x = tf.keras.layers.GRU(units1, return_sequences=True, activation="tanh")(inp)
    x = tf.keras.layers.Dropout(0.20)(x)
    x = tf.keras.layers.GRU(units2, activation="tanh")(x)
    x = tf.keras.layers.LayerNormalization()(x)
    x = tf.keras.layers.Dense(96, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    reg = tf.keras.layers.Dense(len(HORIZONS), name="regression")(x)
    clf = tf.keras.layers.Dense(len(HORIZONS), activation="sigmoid", name="classification")(x)
    m = tf.keras.Model(inp, [reg, clf])
    opt = tf.keras.optimizers.Adam(learning_rate=CFG["LR"], clipnorm=1.0)
    m.compile(optimizer=opt,
              loss={"regression": weighted_mse(HORIZON_LOSS_WEIGHTS), "classification": weighted_bce(HORIZON_LOSS_WEIGHTS)},
              loss_weights={"regression":1.0,"classification":0.8}, metrics={"classification":"accuracy"})
    return m

def run(data_file, out_dir, cfg):
    out_dir=Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    df = load_df(data_file)
    X,Yr,Yd,scaler,feats = prepare_xy(df, cfg["SEQ_LEN"])
    n=len(X); split=int(0.85*n)
    Xtr,Xv=X[:split],X[split:]; ytr_r,yv_r=Yr[:split],Yr[split:]; ytr_d,yv_d=Yd[:split],Yd[split:]
    model=build_model(X.shape[2],cfg["SEQ_LEN"],cfg["UNITS1"],cfg["UNITS2"])
    model.summary(print_fn=logging.info)
    ckpt=Path(out_dir)/"best_model.h5"; savedmodel_dir=Path(out_dir)/"saved_model"
    cbs=[tf.keras.callbacks.ModelCheckpoint(str(ckpt), monitor="val_loss", save_best_only=True, verbose=1),
         tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=cfg["PATIENCE"], restore_best_weights=True, verbose=1),
         tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6, verbose=1)]
    train_ds=tf.data.Dataset.from_tensor_slices((Xtr, {"regression":ytr_r,"classification":ytr_d})).shuffle(2000).batch(cfg["BATCH"]).prefetch(tf.data.AUTOTUNE)
    val_ds=tf.data.Dataset.from_tensor_slices((Xv, {"regression":yv_r,"classification":yv_d})).batch(cfg["BATCH"]).prefetch(tf.data.AUTOTUNE)
    hist=model.fit(train_ds, validation_data=val_ds, epochs=cfg["EPOCHS"], callbacks=cbs, verbose=1)
    joblib.dump({"scaler":scaler,"feature_cols":feats,"seq_len":cfg["SEQ_LEN"]}, Path(out_dir)/"scaler_and_cols.pkl")
    (Path(out_dir)/"cfg.json").write_text(json.dumps(cfg))
    try:
        custom=get_custom_objects(HORIZON_LOSS_WEIGHTS)
        best=tf.keras.models.load_model(str(ckpt), custom_objects=custom)
        best.save(str(savedmodel_dir), include_optimizer=False)
    except Exception as e:
        logging.warning("SavedModel export failed: %s", e)
    # eval
    try:
        custom=get_custom_objects(HORIZON_LOSS_WEIGHTS)
        best=tf.keras.models.load_model(str(ckpt), custom_objects=custom)
        preds=best.predict(Xv, batch_size=cfg["BATCH"])
        pred_r, pred_c = preds[0], preds[1]
        rmse_list=[float(np.sqrt(mean_squared_error(yv_r[:,i], pred_r[:,i]))) for i in range(len(HORIZONS))]
        acc_list=[float(accuracy_score(yv_d[:,i], (pred_c[:,i]>=0.5).astype(int))) for i in range(len(HORIZONS))]
    except Exception as e:
        logging.exception("Eval failed: %s", e); rmse_list=[None]*len(HORIZONS); acc_list=[None]*len(HORIZONS)
    rpt=Path(out_dir)/"training_report.txt"
    lines=[f"Phase-6E XRPUSDT Report", f"CFG: {cfg}", f"Samples: total_seq={n}, train={len(Xtr)}, val={len(Xv)}"]
    for i,h in enumerate(HORIZONS): lines.append(f"{h}: RMSE={rmse_list[i]}, ACC={acc_list[i]}")
    lines.append(f"Model saved (h5): {ckpt}"); lines.append(f"Scaler & cols: {Path(out_dir)/'scaler_and_cols.pkl'}")
    rpt.write_text("\n".join(map(str,lines))); logging.info("\n"+"\n".join(lines))

def cli():
    p=argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--out", type=Path, default=OUT_DIR)
    p.add_argument("--epochs", type=int, default=CFG["EPOCHS"])
    p.add_argument("--batch", type=int, default=CFG["BATCH"])
    p.add_argument("--seq_len", type=int, default=CFG["SEQ_LEN"])
    p.add_argument("--units1", type=int, default=CFG["UNITS1"])
    p.add_argument("--units2", type=int, default=CFG["UNITS2"])
    p.add_argument("--lr", type=float, default=CFG["LR"])
    args=p.parse_args()
    cfg={**CFG,"EPOCHS":args.epochs,"BATCH":args.batch,"SEQ_LEN":args.seq_len,"UNITS1":args.units1,"UNITS2":args.units2,"LR":args.lr}
    run(args.data, args.out, cfg)

if __name__=="__main__":
    cli()
