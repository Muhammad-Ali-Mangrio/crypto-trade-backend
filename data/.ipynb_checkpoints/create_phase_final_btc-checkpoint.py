# data/create_phase_final_btc.py
"""
Create Phase-Final dataset for BTCUSDT:
 - Loads datasets/processed_phase1/BTCUSDT_phase1.parquet (multi-timeframe features already present)
 - Adds Pro technical indicators (per timeframe: 1h, 4h, 1d)
 - Creates regression targets: percent change for 1h, 6h, 12h, 24h (anchor: 1h_close)
 - Saves to datasets/processed_phase_final/BTCUSDT_phase_final.parquet
"""
from pathlib import Path
import pandas as pd
import numpy as np

IN = Path("datasets/processed_phase1/BTCUSDT_phase1.parquet")
OUT_DIR = Path("datasets/processed_phase_final")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT = OUT_DIR / "BTCUSDT_phase_final.parquet"

HORIZONS = {"1h": 1, "6h": 6, "12h": 12, "24h": 24}  # steps in hours (anchor 1h)
TFS = ["1h", "4h", "1d"]  # pro indicators on these timeframes

def add_indicators(df, tf):
    # expect columns like "{tf}_close", "{tf}_high", "{tf}_low", "{tf}_volume"
    c_close = f"{tf}_close"
    c_high = f"{tf}_high"
    c_low = f"{tf}_low"
    c_vol = f"{tf}_volume"
    if c_close not in df.columns:
        return df
    s = df[c_close].astype(float)
    h = df[c_high].astype(float) if c_high in df.columns else s
    l = df[c_low].astype(float) if c_low in df.columns else s
    v = df[c_vol].astype(float) if c_vol in df.columns else 0.0

    # Momentum: RSI (14)
    delta = s.diff()
    up = delta.clip(lower=0.0).rolling(14).mean()
    down = -delta.clip(upper=0.0).rolling(14).mean()
    rsi = 100 - (100 / (1 + (up / (down + 1e-9))))
    df[f"{tf}_rsi14"] = rsi.fillna(method="ffill").fillna(50.0)

    # EMA short and long
    df[f"{tf}_ema12"] = s.ewm(span=12, adjust=False).mean()
    df[f"{tf}_ema26"] = s.ewm(span=26, adjust=False).mean()
    df[f"{tf}_ema_diff"] = df[f"{tf}_ema12"] - df[f"{tf}_ema26"]

    # MACD signal (12-26) & MACD histogram (use 9 EMA of macd)
    macd = df[f"{tf}_ema_diff"]
    macd_sig = macd.ewm(span=9, adjust=False).mean()
    df[f"{tf}_macd_hist"] = (macd - macd_sig).fillna(0.0)

    # Simple moving averages
    df[f"{tf}_sma20"] = s.rolling(20).mean()
    df[f"{tf}_sma50"] = s.rolling(50).mean()
    df[f"{tf}_sma_diff"] = df[f"{tf}_sma20"] - df[f"{tf}_sma50"]

    # Bollinger-like: rolling std and band width
    sd20 = s.rolling(20).std()
    df[f"{tf}_bb_width"] = (sd20 * 2) / (s.rolling(20).mean().replace(0, np.nan)).fillna(0)

    # Volatility: rolling std returns
    ret = s.pct_change().fillna(0)
    df[f"{tf}_volatility_20rtn_std"] = ret.rolling(20).std().fillna(0)

    # OBV
    sign = np.sign(s.diff().fillna(0))
    obv = (sign * v).cumsum()
    df[f"{tf}_obv"] = obv.fillna(0)

    # ATR (approx using high/low)
    tr = pd.concat([h - l, (h - s.shift()).abs(), (l - s.shift()).abs()], axis=1).max(axis=1)
    df[f"{tf}_atr14"] = tr.rolling(14).mean().fillna(0)

    return df

def main():
    if not IN.exists():
        raise FileNotFoundError(f"Phase1 file not found: {IN}")
    df = pd.read_parquet(IN)
    # create copy to avoid overwriting
    df = df.copy()
    # add indicators per timeframe
    for tf in TFS:
        df = add_indicators(df, tf)

    # Create targets (percent change) using 1h_close anchor
    if "1h_close" not in df.columns:
        raise RuntimeError("1h_close missing in phase1 dataset.")
    base = df["1h_close"].astype(float)
    for name, step in HORIZONS.items():
        df[f"target_pct_{name}"] = (base.shift(-step) - base) / base

    # Drop rows where targets are NaN
    target_cols = [f"target_pct_{h}" for h in HORIZONS.keys()]
    df = df.dropna(subset=target_cols).reset_index(drop=True)

    # Fill remaining NaNs in indicators sensibly
    df = df.fillna(method="ffill").fillna(method="bfill").fillna(0.0)

    # Save parquet
    df.to_parquet(OUT, index=False)
    print("✅ Phase-Final dataset saved:", OUT)
    print("Shape:", df.shape)
    print("Sample target stats:")
    for c in target_cols:
        print(c, "mean:", df[c].mean(), "std:", df[c].std())

if __name__ == "__main__":
    main()
