# data/BinanceCoin/create_features_bnb_phase9.py
"""
Phase-9 feature generator for BNBUSDT (1h-specialized features).
Saves:
  datasets/processed/BNBUSDT/processed_phase9/BNBUSDT_phase9.parquet
CSV fallback saved as ..._phase9.csv if parquet fails.

Usage:
  python -m data.BinanceCoin.create_features_bnb_phase9
(or run directly)
"""
from pathlib import Path
import numpy as np
import pandas as pd

# optional dependency
try:
    import ta
except Exception:
    ta = None

RAW_PHASE4 = Path("datasets/processed/BNBUSDT/processed_phase4/BNBUSDT_phase4.parquet")
OUT_DIR = Path("datasets/processed/BNBUSDT/processed_phase9")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PQ = OUT_DIR / "BNBUSDT_phase9.parquet"
OUT_CSV = OUT_DIR / "BNBUSDT_phase9.csv"

def safe_write(df):
    try:
        df.to_parquet(OUT_PQ)
        return True
    except Exception:
        df.to_csv(OUT_CSV, index=False)
        return False

def _rolling_slope(s: pd.Series, window:int):
    # compute linear slope (OLS) of last window returns normalized by last value
    out = pd.Series(0.0, index=s.index)
    if len(s) < 3:
        return out.fillna(0.0)
    idx = np.arange(window)
    denom = (window * (window**2 - 1) / 12.0)  # sum((i-mean)^2) for i=0..w-1
    for i in range(len(s)):
        start = max(0, i - window + 1)
        block = s.iloc[start:i+1].values
        if len(block) < 3:
            out.iloc[i] = 0.0
            continue
        x = np.arange(len(block))
        xm = x.mean()
        ym = block.mean()
        num = np.sum((x - xm) * (block - ym))
        den = np.sum((x - xm)**2)
        slope = num / (den + 1e-9)
        out.iloc[i] = slope
    return out.fillna(0.0)

def add_features(df):
    df = df.copy()
    # anchor columns expected from phase4
    anchor_close = "15m_close"
    anchor_open = "15m_open"
    anchor_high = "15m_high"
    anchor_low = "15m_low"
    anchor_vol = "15m_volume"

    # Basic pct returns at multiple lags (captures short/medium momentum)
    df["ret_1"] = df[anchor_close].pct_change(1).fillna(0)
    df["ret_4"] = df[anchor_close].pct_change(4).fillna(0)
    df["ret_8"] = df[anchor_close].pct_change(8).fillna(0)
    df["ret_16"] = df[anchor_close].pct_change(16).fillna(0)

    # Multi-scale volatility (std of returns)
    df["vol_1h"] = df["ret_1"].rolling(window=4, min_periods=1).std().fillna(0)
    df["vol_4h"] = df["ret_1"].rolling(window=16, min_periods=1).std().fillna(0)
    df["vol_24h"] = df["ret_1"].rolling(window=96, min_periods=1).std().fillna(0)

    # Momentum slopes (sensitivity to short-term trends)
    df["slope_8"] = _rolling_slope(df["ret_1"], window=8)
    df["slope_16"] = _rolling_slope(df["ret_1"], window=16)
    df["slope_32"] = _rolling_slope(df["ret_1"], window=32)

    # RSI / MACD / ATR via 'ta' if available, else fallback simple approximations
    if ta is not None:
        df["rsi14"] = ta.momentum.rsi(df[anchor_close], window=14).fillna(0)
        macd = ta.trend.MACD(df[anchor_close])
        df["macd"] = macd.macd().fillna(0)
        df["macd_sig"] = macd.macd_signal().fillna(0)
        df["macd_hist"] = df["macd"] - df["macd_sig"]
        df["atr14"] = ta.volatility.average_true_range(df[anchor_high], df[anchor_low], df[anchor_close], window=14).fillna(0)
    else:
        df["rsi14"] = df["ret_1"].rolling(14).mean().fillna(0)
        df["macd_hist"] = df["ret_1"].ewm(span=12).mean() - df["ret_1"].ewm(span=26).mean()
        df["atr14"] = (df[anchor_high] - df[anchor_low]).rolling(14).mean().fillna(0)

    # EMA cross / ratios
    df["ema8"] = df[anchor_close].ewm(span=8).mean()
    df["ema21"] = df[anchor_close].ewm(span=21).mean()
    df["ema_ratio"] = (df["ema8"] - df["ema21"]).fillna(0)

    # Rolling kurtosis / skew as distributional features
    df["ret_kurt_16"] = df["ret_1"].rolling(16, min_periods=1).apply(pd.Series.kurt, raw=False).fillna(0)
    df["ret_skew_16"] = df["ret_1"].rolling(16, min_periods=1).apply(pd.Series.skew, raw=False).fillna(0)

    # FFT energy on rolling windows (captures cyclical energy)
    def rolling_fft_energy(series, window=32):
        out = pd.Series(0.0, index=series.index)
        for i in range(len(series)):
            start = max(0, i - window + 1)
            block = series.iloc[start:i+1].values
            if len(block) < 8:
                out.iloc[i] = 0.0
                continue
            fft = np.fft.rfft(block - np.mean(block))
            energy = np.sum(np.abs(fft)**2) / (len(fft) + 1e-9)
            out.iloc[i] = energy
        return out.fillna(0.0)
    df["fft_energy_32"] = rolling_fft_energy(df["ret_1"], window=32)

    # Liquidity proxies
    trades_col = None
    for c in df.columns:
        if "trade" in c.lower() or "trades" in c.lower():
            trades_col = c
            break
    if trades_col:
        df["trades_1h_mean"] = df[trades_col].rolling(4, min_periods=1).mean().fillna(0)
        df["trades_ratio"] = df[trades_col] / (df[trades_col].rolling(16, min_periods=1).mean() + 1e-9)
    else:
        df["trades_1h_mean"] = 0.0
        df["trades_ratio"] = 0.0

    # Volume momentum
    df["volroc_5"] = df.get(anchor_vol, pd.Series(0, index=df.index)).pct_change(5).fillna(0)
    df["vwap"] = ((df[anchor_high] + df[anchor_low] + df[anchor_close]) / 3.0 * df.get(anchor_vol, pd.Series(0))).rolling(16, min_periods=1).sum() / \
                 (df.get(anchor_vol, pd.Series(0)).rolling(16, min_periods=1).sum() + 1e-9)
    df["vwap_ratio"] = df["vwap"] / (df[anchor_close] + 1e-9)

    # Build targets (1h,6h,12h,24h) if not present (anchor = 15m)
    horizons = {"1h":4, "6h":24, "12h":48, "24h":96}
    for name, steps in horizons.items():
        tgt = f"target_{name}"
        tgt_pct = f"target_pct_{name}"
        dirc = f"dir_{name}"
        if tgt not in df.columns:
            df[tgt] = df[anchor_close].shift(-steps)
        if tgt_pct not in df.columns:
            df[tgt_pct] = (df[tgt] - df[anchor_close]) / (df[anchor_close] + 1e-9) * 100.0
        if dirc not in df.columns:
            df[dirc] = (df[tgt_pct] > 0).astype(int)

    # Trim rows with future NaNs due to shifting
    max_shift = max(horizons.values())
    df = df.iloc[:-max_shift].copy()

    # Cleaning
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.fillna(method="ffill", inplace=True)
    df.fillna(method="bfill", inplace=True)
    df = df.dropna().reset_index(drop=True)
    return df

def main():
    if not RAW_PHASE4.exists():
        raise FileNotFoundError(f"Phase4 source missing: {RAW_PHASE4}. Run create_features_bnb_phase4 first.")
    print("📂 Using source dataset:", RAW_PHASE4)
    df = pd.read_parquet(RAW_PHASE4)
    print("📥 Input shape:", df.shape)
    out = add_features(df)
    print("📊 Output shape:", out.shape)
    ok = safe_write(out)
    if ok:
        print("✅ Saved Phase-9 parquet →", OUT_PQ)
    else:
        print("⚠️ Parquet write failed; CSV saved →", OUT_CSV)

if __name__ == "__main__":
    main()
