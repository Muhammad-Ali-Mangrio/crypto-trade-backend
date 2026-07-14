# data/BinanceCoin/create_features_bnb_phase10.py
"""
Create Phase-10 features for BNB (BNBUSDT) — BNB-only, stable & error-free.
Outputs:
  datasets/processed/BNBUSDT/processed_phase10/BNBUSDT_phase10.parquet
"""
from pathlib import Path
import pandas as pd
import numpy as np

try:
    import ta
except Exception:
    raise RuntimeError("Install 'ta' → pip install ta")

PHASE4 = Path("datasets/processed/BNBUSDT/processed_phase4/BNBUSDT_phase4.parquet")
OUT_DIR = Path("datasets/processed/BNBUSDT/processed_phase10")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_FILE = OUT_DIR / "BNBUSDT_phase10.parquet"
OUT_CSV = OUT_DIR / "BNBUSDT_phase10.csv"

HORIZONS = {"1h":4, "6h":24, "12h":48, "24h":96}

def safe_write(df):
    try:
        df.to_parquet(OUT_FILE)
        return True
    except:
        df.to_csv(OUT_CSV, index=False)
        return False

def rolling_entropy(series, window=16, bins=8):
    out = np.zeros(len(series))
    arr = series.fillna(0).values
    for i in range(len(arr)):
        s = max(0, i - window + 1)
        block = arr[s : i+1]
        if len(block) < 4:
            continue
        hist, _ = np.histogram(block, bins=bins, density=True)
        hist = hist[hist > 0]
        out[i] = -np.sum(hist * np.log(hist + 1e-12))
    return out

def build_features(df):
    df = df.copy()
    close = "15m_close"
    high  = "15m_high"
    low   = "15m_low"
    vol   = "15m_volume"

    # basic returns
    df["ret_1"]  = df[close].pct_change(1).fillna(0)
    df["ret_4"]  = df[close].pct_change(4).fillna(0)
    df["ret_8"]  = df[close].pct_change(8).fillna(0)
    df["ret_16"] = df[close].pct_change(16).fillna(0)

    # volatility
    df["vol_1h"]  = df["ret_1"].rolling(4).std().fillna(0)
    df["vol_4h"]  = df["ret_1"].rolling(16).std().fillna(0)
    df["vol_1d"]  = df["ret_1"].rolling(96).std().fillna(0)

    # VWAP ratio
    tp = (df[high] + df[low] + df[close]) / 3.0
    vol_s = df.get(vol, pd.Series(0, index=df.index))
    vwap = (tp * vol_s).rolling(16).sum() / (vol_s.rolling(16).sum() + 1e-9)
    df["vwap_ratio"] = (vwap / (df[close] + 1e-9)).fillna(0)

    # TA indicators
    df["ema8"] = ta.trend.ema_indicator(df[close], 8).fillna(0)
    df["ema21"] = ta.trend.ema_indicator(df[close], 21).fillna(0)
    df["ema8_21_diff"] = df["ema8"] - df["ema21"]

    macd = ta.trend.MACD(df[close])
    df["macd"] = macd.macd().fillna(0)
    df["macd_signal"] = macd.macd_signal().fillna(0)
    df["macd_hist"] = macd.macd_diff().fillna(0)

    df["rsi14"] = ta.momentum.rsi(df[close], 14).fillna(0)

    bb = ta.volatility.BollingerBands(df[close], 20)
    df["bb_width"] = (bb.bollinger_hband() - bb.bollinger_lband()) / (bb.bollinger_mavg() + 1e-9)

    df["atr14"] = ta.volatility.average_true_range(df[high], df[low], df[close], 14).fillna(0)

    # entropy
    df["ret_entropy_16"] = rolling_entropy(df["ret_1"], 16)

    # autocorr
    df["autocorr_4"] = df["ret_1"].rolling(16).apply(
        lambda x: pd.Series(x).autocorr(4) if len(x) > 4 else 0,
        raw=False
    ).fillna(0)

    # --- FIXED z-score (no arr[-1], vectorized & stable) ---
    df["vol_zscore_1h"] = (vol_s - vol_s.rolling(4).mean()) / (vol_s.rolling(4).std() + 1e-9)
    df["vol_zscore_1h"] = df["vol_zscore_1h"].fillna(0)

    # volume rate of change
    df["vol_roc_5"] = vol_s.pct_change(5).fillna(0)

    # trades if exists
    trades_col = next((c for c in df.columns if "trade" in c.lower()), None)
    if trades_col:
        df["trades_1h_mean"] = df[trades_col].rolling(4).mean().fillna(0)
        df["trades_4h_mean"] = df[trades_col].rolling(16).mean().fillna(0)
    else:
        df["trades_1h_mean"] = 0
        df["trades_4h_mean"] = 0

    # targets
    for name, steps in HORIZONS.items():
        df[f"target_{name}"] = df[close].shift(-steps)
        df[f"target_pct_{name}"] = (
            (df[f"target_{name}"] - df[close])
            / (df[close] + 1e-9) * 100
        )
        df[f"dir_{name}"] = (df[f"target_pct_{name}"] > 0).astype(int)

    # drop last rows (future NaN)
    df = df.iloc[:-max(HORIZONS.values())]

    df.fillna(method="ffill", inplace=True)
    df.fillna(method="bfill", inplace=True)

    df = df.dropna().reset_index(drop=True)
    return df

def main():
    if not PHASE4.exists():
        raise FileNotFoundError("Phase-4 file not found")
    print("📂 Using source:", PHASE4)

    df = pd.read_parquet(PHASE4)
    print("📊 Input shape:", df.shape)

    df2 = build_features(df)
    print("📈 Output shape:", df2.shape)

    ok = safe_write(df2)
    if ok:
        print("✅ Saved →", OUT_FILE)
    else:
        print("⚠️ Parquet failed → CSV saved:", OUT_CSV)

if __name__ == "__main__":
    main()
