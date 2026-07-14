"""
Create Phase-8 features for BNB (BNBUSDT).
------------------------------------------------------------
Outputs:
  ✅ datasets/processed/BNB/processed_phase8/BNBUSDT_phase8.parquet
  ⚙️ CSV fallback: datasets/processed/BNB/processed_phase8/BNBUSDT_phase8.csv

Requires:
  pip install ta pandas numpy

Purpose:
  - Builds advanced feature set for predictive modeling
  - Derived from Phase-4 (or later) processed datasets
  - Adds volatility, entropy, autocorr, liquidity, VWAP, MACD, RSI, Bollinger, EMA ratios, etc.
"""

from pathlib import Path
import pandas as pd
import numpy as np

# --- Technical Analysis Library ---
try:
    import ta
except Exception as e:
    raise RuntimeError("Please install 'ta' library: pip install ta") from e


# ==============================
# CONFIGURATION
# ==============================
RAW_DIR = Path("datasets/raw/BNBUSDT")
OUT_DIR = Path("datasets/processed/BNBUSDT/processed_phase8")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_FILE = OUT_DIR / "BNBUSDT_phase8.parquet"
OUT_CSV = OUT_DIR / "BNBUSDT_phase8.csv"

PHASE4_CANDIDATES = [
    Path("datasets/processed/BNBUSDT/processed_phase4/BNBUSDT_phase4.parquet"),
    Path("datasets/processed/BNBUSDT/processed_phase6E/BNBUSDT_phase6E.parquet"),
]


# ==============================
# HELPERS
# ==============================
def find_phase4():
    for p in PHASE4_CANDIDATES:
        if p.exists():
            print("📂 Using source dataset:", p)
            return p
    raise FileNotFoundError("❌ No Phase-4+ dataset found for BNB. Please generate one first.")


def _safe_write(df: pd.DataFrame):
    try:
        df.to_parquet(OUT_FILE, index=False)
        print(f"✅ Saved Phase-8 parquet → {OUT_FILE}")
    except Exception:
        df.to_csv(OUT_CSV, index=False)
        print(f"⚠️ Parquet write failed — CSV fallback saved → {OUT_CSV}")


# ==============================
# FEATURE ENGINEERING
# ==============================
def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # anchor columns
    anchor_close = "15m_close"
    anchor_open = "15m_open"
    anchor_high = "15m_high"
    anchor_low = "15m_low"
    anchor_vol = "15m_volume"

    # --- returns ---
    df["ret_1"] = df[anchor_close].pct_change(1).fillna(0)
    df["ret_4"] = df[anchor_close].pct_change(4).fillna(0)
    df["ret_8"] = df[anchor_close].pct_change(8).fillna(0)

    # --- rolling volatility ---
    df["vol_1h"] = df["ret_1"].rolling(4, min_periods=1).std().fillna(0)
    df["vol_4h"] = df["ret_1"].rolling(16, min_periods=1).std().fillna(0)
    df["vol_24h"] = df["ret_1"].rolling(96, min_periods=1).std().fillna(0)

    # --- VWAP ratio ---
    tp = (df[anchor_high] + df[anchor_low] + df[anchor_close]) / 3.0
    vol_series = df.get(anchor_vol, pd.Series(0, index=df.index))
    vwap = (
        (tp * vol_series).rolling(16, min_periods=1).sum() /
        (vol_series.rolling(16, min_periods=1).sum() + 1e-9)
    )
    df["vwap_ratio"] = (vwap / (df[anchor_close] + 1e-9)).fillna(0)

    # --- MACD / RSI / Bollinger / ATR ---
    try:
        df["15m_macd"] = ta.trend.macd(df[anchor_close]).fillna(0)
        df["15m_macd_signal"] = ta.trend.macd_signal(df[anchor_close]).fillna(0)
        df["15m_macd_hist"] = df["15m_macd"] - df["15m_macd_signal"]
    except Exception:
        df["15m_macd"] = df["15m_macd_signal"] = df["15m_macd_hist"] = 0

    df["15m_rsi14"] = ta.momentum.rsi(df[anchor_close], window=14).fillna(0)
    bb = ta.volatility.BollingerBands(df[anchor_close], window=20)
    df["15m_bb_width"] = (bb.bollinger_hband() - bb.bollinger_lband()) / (bb.bollinger_mavg() + 1e-9)
    df["15m_atr14"] = ta.volatility.average_true_range(df[anchor_high], df[anchor_low], df[anchor_close], window=14).fillna(0)

    # --- Entropy of returns ---
    def rolling_entropy(s, window=16):
        out = np.zeros(len(s))
        for i in range(window, len(s)):
            block = s.iloc[i - window:i].values
            hist, _ = np.histogram(block, bins=8, density=True)
            hist = hist[hist > 0]
            out[i] = -np.sum(hist * np.log(hist + 1e-9))
        return pd.Series(out, index=s.index).fillna(0)

    df["ret_entropy_16"] = rolling_entropy(df["ret_1"].fillna(0), window=16)

    # --- Autocorrelation ---
    df["autocorr_4"] = df["ret_1"].rolling(16, min_periods=5).apply(
        lambda x: pd.Series(x).autocorr(lag=4), raw=False
    ).fillna(0)

    # --- Volume features ---
    df["vol_roc_5"] = vol_series.pct_change(5).fillna(0)
    df["vol_zscore_1h"] = (
        (vol_series - vol_series.rolling(4, min_periods=1).mean()) /
        (vol_series.rolling(4, min_periods=1).std() + 1e-9)
    ).fillna(0)

    # --- EMA ratios ---
    df["ema8"] = ta.trend.ema_indicator(df[anchor_close], window=8).fillna(0)
    df["ema21"] = ta.trend.ema_indicator(df[anchor_close], window=21).fillna(0)
    df["ema8_21_diff"] = df["ema8"] - df["ema21"]

    # --- Liquidity proxy ---
    trades_col = next((c for c in df.columns if "trade" in c.lower()), None)
    if trades_col:
        df["trades_1h_mean"] = df[trades_col].rolling(4, min_periods=1).mean().fillna(0)
        df["trades_4h_mean"] = df[trades_col].rolling(16, min_periods=1).mean().fillna(0)
    else:
        df["trades_1h_mean"] = 0.0
        df["trades_4h_mean"] = 0.0

    # --- Target creation (multi-horizon) ---
    horizons = {"1h": 4, "6h": 24, "12h": 48, "24h": 96}
    for name, steps in horizons.items():
        tgt = f"target_{name}"
        tgt_pct = f"target_pct_{name}"
        dirc = f"dir_{name}"
        if tgt not in df.columns:
            df[tgt] = df[anchor_close].shift(-steps)
        df[tgt_pct] = ((df[tgt] - df[anchor_close]) / (df[anchor_close] + 1e-9)) * 100.0
        df[dirc] = (df[tgt_pct] > 0).astype(int)

    # Drop rows with NaNs from future shifts
    df = df.iloc[:-max(horizons.values())].copy()

    # Fill & clean
    df.fillna(method="ffill", inplace=True)
    df.fillna(method="bfill", inplace=True)
    df.dropna(inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


# ==============================
# MAIN EXECUTION
# ==============================
def main():
    src = find_phase4()
    print("📥 Loading source:", src)
    df = pd.read_parquet(src)
    print("📊 Input shape:", df.shape)

    df_out = add_features(df)
    print("✅ Output shape:", df_out.shape)

    _safe_write(df_out)


if __name__ == "__main__":
    main()
