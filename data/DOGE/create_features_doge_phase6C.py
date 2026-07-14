# data/create_features_doge_phase6C.py
"""
Create Phase-6C features for DOGEUSDT:
 - Loads Phase-4 parquet (created earlier by create_features_doge_phase4.py)
 - Adds extra short-term features targeted to improve 1h & 6h predictions:
     * 1h & 6h returns, momentum, RSI variants, ATR deltas, vol ROCs
     * rolling std (vol) and short EMA diffs
 - Saves datasets/processed_phase6C/DOGEUSDT_phase6C.parquet and CSV fallback.
"""
from pathlib import Path
import pandas as pd
import numpy as np

try:
    import ta
except Exception as e:
    raise RuntimeError("Please install 'ta' package (pip install ta) before running this script.") from e

PHASE4 = Path("datasets/processed/DOGEUSDT/processed_phase4/DOGEUSDT_phase4.parquet")
OUT_DIR = Path("datasets/processed/DOGEUSDT/processed_phase6C")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PQ = OUT_DIR / "DOGEUSDT_phase6C.parquet"
OUT_CSV = OUT_DIR / "DOGEUSDT_phase6C.csv"

# horizons in 15m units (anchor = 15m)
HORIZONS = {
    "1h": 4,
    "6h": 24,
    "12h": 48,
    "24h": 96,
}

def _safe_parquet_write(df, path):
    try:
        df.to_parquet(path)
        return True
    except Exception:
        df.to_csv(OUT_CSV, index=False)
        return False

def add_short_term_features(df):
    # df assumed to already contain 15m_close etc and indicators from phase4
    out = df.copy()

    # ensure numeric columns exist
    out = out.reset_index(drop=True)

    # easy helper to get close series
    close = out["15m_close"].astype(float)

    # short-term returns
    out["ret_1"] = close.pct_change(1).fillna(0)
    out["ret_4"] = close.pct_change(4).fillna(0)   # 1h
    out["ret_24"] = close.pct_change(24).fillna(0)  # 6h

    # momentum features (rolling)
    out["mom_4"] = close.diff(4).fillna(0)
    out["mom_24"] = close.diff(24).fillna(0)

    # short-term volatility (rolling std) (in 15m units)
    out["vol_4"] = close.pct_change().rolling(8, min_periods=1).std().fillna(0)
    out["vol_24"] = close.pct_change().rolling(24, min_periods=1).std().fillna(0)

    # ATR deltas using available high/low/close
    if all(c in out.columns for c in ["15m_high", "15m_low", "15m_close"]):
        out["atr_14_15m"] = ta.volatility.average_true_range(out["15m_high"], out["15m_low"], out["15m_close"], window=14).fillna(0)
        out["atr_diff_4"] = out["atr_14_15m"].diff(4).fillna(0)
        out["atr_diff_24"] = out["atr_14_15m"].diff(24).fillna(0)
    else:
        out["atr_14_15m"] = 0.0
        out["atr_diff_4"] = 0.0
        out["atr_diff_24"] = 0.0

    # RSI short windows
    out["rsi_6"] = ta.momentum.rsi(close, window=6).fillna(50)
    out["rsi_12"] = ta.momentum.rsi(close, window=12).fillna(50)

    # EMA differences (fast - slow) for microtrend
    out["ema8"] = ta.trend.ema_indicator(close, window=8).fillna(close)
    out["ema21"] = ta.trend.ema_indicator(close, window=21).fillna(close)
    out["ema8_21_diff"] = (out["ema8"] - out["ema21"]).fillna(0)

    # volume derived features
    if "15m_volume" in out.columns:
        vol = out["15m_volume"].astype(float).fillna(0)
        out["vol_roc_3"] = vol.pct_change(3).fillna(0)
        out["vol_roc_12"] = vol.pct_change(12).fillna(0)
        out["vol_mean_24"] = vol.rolling(24, min_periods=1).mean().fillna(0)
    else:
        out["vol_roc_3"] = 0.0
        out["vol_roc_12"] = 0.0
        out["vol_mean_24"] = 0.0

    # combine some cross-timeframe diffs if 1h / 1d features present
    if any(c.startswith("1h_") for c in out.columns):
        # map 1h_close to align with 15m rows (phase4 had aligned indices)
        out["1h_close_num"] = out.get("1h_close", out["15m_close"]).astype(float).fillna(method="ffill").fillna(method="bfill")
        out["diff_1h_vs_15m"] = (out["1h_close_num"] - out["15m_close"]) / out["15m_close"]
    else:
        out["diff_1h_vs_15m"] = 0.0

    # keep only finite numbers and fill
    for c in out.columns:
        if out[c].dtype == object:
            # try convert
            try:
                out[c] = pd.to_numeric(out[c], errors="coerce")
            except Exception:
                pass
    out = out.fillna(method="ffill").fillna(method="bfill").fillna(0)

    return out

def create_phase6C():
    if not PHASE4.exists():
        raise FileNotFoundError(f"Phase-4 file missing: {PHASE4} — run create_features_doge_phase4.py first.")
    print("🚀 Loading Phase-4 dataset...")
    df = pd.read_parquet(PHASE4)

    print("ℹ️ Adding short-term (1h/6h-focused) features...")
    df2 = add_short_term_features(df)

    # ensure targets exist (if not, warn — Phase-4 should already produce targets)
    # keep only rows where future target exists (avoid tail with NaNs)
    # Phase-4 used max horizon 96 steps
    max_steps = max(HORIZONS.values())
    df2 = df2.iloc[:-max_steps].copy()

    print(f"✅ Final Phase-6C dataframe shape: {df2.shape}")
    ok = _safe_parquet_write(df2, OUT_PQ)
    if ok:
        print(f"✅ Saved Phase-6C parquet → {OUT_PQ}")
    else:
        print(f"⚠️ parquet write failed — CSV fallback saved → {OUT_CSV}")

if __name__ == "__main__":
    create_phase6C()
