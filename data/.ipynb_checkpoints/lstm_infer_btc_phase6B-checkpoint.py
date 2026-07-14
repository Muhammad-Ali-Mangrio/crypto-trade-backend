# data/lstm_infer_btc_phase6B.py
from pathlib import Path
import tensorflow as tf, joblib, pandas as pd, numpy as np
from binance.client import Client
from datetime import datetime

MODEL=Path("models/BTCUSDT_phase6B/best_model.h5")
META=Path("models/BTCUSDT_phase6B/scaler_and_cols.pkl")
DATA=Path("datasets/processed_phase6B/BTCUSDT_phase6B.parquet")
H=["1h","6h","12h","24h"]

def prepare_input(meta):
    seq=meta["seq_len"];sc=meta["scaler"];cols=meta["feature_cols"]
    df=pd.read_parquet(DATA); ts=[c for c in df.columns if "timestamp" in c]
    X=sc.transform(df.drop(columns=ts,errors="ignore")[cols].astype(float).values)
    return X[-seq:].reshape(1,seq,X.shape[1])

def get_price():
    c=Client();return float(c.get_symbol_ticker(symbol="BTCUSDT")["price"])

def infer():
    m=tf.keras.models.load_model(str(MODEL))
    meta=joblib.load(META)
    X=prepare_input(meta)
    r,p=m.predict(X,verbose=0)
    price=get_price(); now=datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
    print(f"\n📌 BTCUSDT — {now}\n💰 Current price: {price:.2f}\n")
    for i,h in enumerate(H):
        pct=float(r[0][i]);prob=float(p[0][i])
        new=price*(1+pct/100);d="UP" if prob>=0.5 else "DOWN";conf=prob if prob>=0.5 else 1-prob
        print(f"{h}: {new:.2f} ({pct:+.3f}%), {d} (conf {conf*100:.1f}%)")

if __name__=="__main__": infer()
