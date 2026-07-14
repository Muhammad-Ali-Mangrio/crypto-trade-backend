# data/fetch_all_1h_advanced.py
"""
Fetch OHLCV (1h) + optional funding/open interest from Binance,
compute extended technical features and targets for 1-hour prediction,
and save the result to datasets/processed_1h/<SYMBOL>_1h_features.csv (and parquet).

Usage:
    python -m data.fetch_all_1h_advanced

Config (edit at top) to change symbol / rows.
"""
from pathlib import Path
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import time
import os

# Try to import binance client (optional). If not present, script will try to read local files.
try:
    from binance.client import Client
except Exception:
    Client = None

# indicators library
try:
    import ta
except Exception as e:
    raise RuntimeError("Please install 'ta' package (pip install ta) before running this script.") from e

# ---------- CONFIG ----------
SYMBOL = "BTCUSDT"
OUT_DIR = Path("datasets/processed_1h")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_CSV = OUT_DIR / f"{SYMBOL}_1h_features.csv"
OUT_PARQUET = OUT_DIR / f"{SYMBOL}_1h_features.parquet"

# how many 1h rows to fetch (max historical)
ROWS_OHLCV = 18000  # ~ 750 days (depending)
# if you use public Client without API keys, rate-limits apply.
USE_BINANCE = True if Client is not None else False

# optional endpoints for funding/openInterest (futures)
FETCH_FUNDING = True
FETCH_OPEN_INTEREST = True

# ---------- Helper functions ----------
def fetch_ohlcv_binance(symbol, limit=1500):
    """Fetch 1h candles from Binance (spot KLines). Will iterate until we have enough rows."""
    if Client is None:
        raise RuntimeError("Binance client not available.")
    client = Client()  # public client
    # Binance API limit per request is 1000 by default for klines; we'll page backwards
    rows = []
    end_ts = None
    to_fetch = limit
    while len(rows) < ROWS_OHLCV:
        cur_limit = min(1000, ROWS_OHLCV - len(rows))
        try:
            k = client.get_klines(symbol=symbol, interval="1h", limit=cur_limit, endTime=end_ts)
        except Exception as e:
            print("Binance kline error:", e)
            break
        if not k:
            break
        # k is oldest->newest; if we paged with endTime we get older; we'll prepend
        for r in k:
            rows.append({
                "timestamp": pd.to_datetime(r[0], unit="ms", utc=True),
                "open": float(r[1]),
                "high": float(r[2]),
                "low": float(r[3]),
                "close": float(r[4]),
                "volume": float(r[5]),
                "trades": int(r[8]),
            })
        # prepare next page: set end_ts to one ms before first candle's openTime
        first_open_ms = k[0][0]
        end_ts = first_open_ms - 1
        # safety sleep
        time.sleep(0.2)
        # break if server doesn't return more
        if len(k) < cur_limit:
            break
    # dedupe and sort by timestamp ascending
    df = pd.DataFrame(rows).drop_duplicates(subset="timestamp").sort_values("timestamp").reset_index(drop=True)
    return df

def fetch_funding_and_oi_dummy(df):
    """
    If real funding/open interest not available (or you don't want to hit another endpoint),
    create proxy features using small rolling transforms of volume/close.
    """
    out = pd.DataFrame(index=df.index)
    out["fundingRate"] = 0.0
    out["openInterest"] = np.nan
    # proxies
    out["fundingRate"] = df["close"].pct_change(24).fillna(0) * 0.0001  # tiny proxy
    out["openInterest"] = df["volume"].rolling(24).mean().fillna(method="bfill")
    return out

def compute_features(df):
    """
    Compute extended indicators using ta (across the 1h dataframe).
    Returns df_features DataFrame aligned with df index (no target shifting yet).
    """
    dfc = df.copy().reset_index(drop=True)
    close = dfc["close"]
    high = dfc["high"]
    low = dfc["low"]
    vol = dfc["volume"]

    out = pd.DataFrame(index=dfc.index)
    # EMA, RSI, ATR, MACD
    out["ema_8"] = ta.trend.ema_indicator(close, window=8)
    out["ema_21"] = ta.trend.ema_indicator(close, window=21)
    macd = ta.trend.MACD(close)
    out["macd"] = macd.macd()
    out["macd_signal"] = macd.macd_signal()
    out["macd_diff"] = macd.macd_diff()
    out["rsi_14"] = ta.momentum.rsi(close, window=14)
    out["atr_14"] = ta.volatility.average_true_range(high, low, close, window=14)
    out["adx_14"] = ta.trend.adx(high, low, close, window=14)
    out["obv"] = ta.volume.on_balance_volume(close, vol)
    out["vol_roc_5"] = vol.pct_change(5).fillna(0)
    out["close_pct_1"] = close.pct_change(1).fillna(0)
    out["close_pct_3"] = close.pct_change(3).fillna(0)
    out["ema8_gt_21"] = (out["ema_8"] > out["ema_21"]).astype(int)

    # candle-based engineered features
    out["hl_range"] = (high - low) / close.replace(0, np.nan)
    out["body_pct"] = (dfc["close"] - dfc["open"]) / dfc["open"].replace(0, np.nan)
    out["upper_wick"] = (dfc["high"] - dfc[["close", "open"]].max(axis=1)) / dfc["open"].replace(0, np.nan)
    out["lower_wick"] = (dfc[["close", "open"]].min(axis=1) - dfc["low"]) / dfc["open"].replace(0, np.nan)

    # fill
    out = out.fillna(method="ffill").fillna(method="bfill").fillna(0)
    return out

def build_targets(df):
    """
    Build target columns:
     - target_close_1h : next 1h close
     - target_pct_1h : percent change relative to current close (in %)
     - dir_1h : binary direction (1 if increase)
    """
    dfc = df.copy()
    dfc["target_close_1h"] = dfc["close"].shift(-1)
    dfc["target_pct_1h"] = (dfc["target_close_1h"] - dfc["close"]) / dfc["close"] * 100.0
    dfc["dir_1h"] = (dfc["target_pct_1h"] > 0).astype(int)
    return dfc[["target_close_1h", "target_pct_1h", "dir_1h"]]

def main():
    print(f"⏳ Fetching data for {SYMBOL} ...")
    # Attempt to fetch via Binance (if available) else look for local files
    df_ohlcv = None
    if USE_BINANCE:
        try:
            df_ohlcv = fetch_ohlcv_binance(SYMBOL, limit=1000)
            print(f"✅ OHLCV fetched: {len(df_ohlcv)} rows")
        except Exception as e:
            print("⚠️ Binance fetch failed:", e)
            df_ohlcv = None

    if df_ohlcv is None:
        # try reading pre-downloaded merged file (older scripts)
        fallback = Path("datasets/processed_1h") / f"{SYMBOL}_1h_merged.csv"
        if fallback.exists():
            df_ohlcv = pd.read_csv(fallback, parse_dates=["timestamp"])
            print("✅ Loaded fallback merged file:", fallback)
        else:
            raise RuntimeError("No OHLCV data available and Binance client not usable.")

    # ensure timestamp is datetime tz-aware UTC
    if not pd.api.types.is_datetime64_any_dtype(df_ohlcv["timestamp"]):
        df_ohlcv["timestamp"] = pd.to_datetime(df_ohlcv["timestamp"], utc=True)
    df_ohlcv = df_ohlcv.sort_values("timestamp").reset_index(drop=True)

    # fetch funding/open interest or compute proxies
    if FETCH_FUNDING or FETCH_OPEN_INTEREST:
        # Placeholder: if you have endpoints, fetch and align here. Otherwise compute proxies.
        proxies = fetch_funding_and_oi_dummy(df_ohlcv)
        print("ℹ️ Funding/open interest proxies computed.")
    else:
        proxies = pd.DataFrame(index=df_ohlcv.index)
        proxies["fundingRate"] = 0.0
        proxies["openInterest"] = np.nan

    # compute technical features
    features = compute_features(df_ohlcv)
    merged = pd.concat([df_ohlcv.reset_index(drop=True), proxies.reset_index(drop=True), features.reset_index(drop=True)], axis=1)

    # build targets
    targets = build_targets(merged)
    final = pd.concat([merged, targets], axis=1)
    # drop last row(s) where target is NaN
    final = final.dropna(subset=["target_close_1h"]).reset_index(drop=True)

    # save
    final.to_csv(OUT_CSV, index=False)
    try:
        final.to_parquet(OUT_PARQUET, index=False)
        print(f"✅ Saved parquet → {OUT_PARQUET}")
    except Exception:
        print("⚠️ parquet write failed (fallback to csv only).")
    print(f"✅ Merged dataset saved: {OUT_CSV} (rows: {len(final)})")

if __name__ == "__main__":
    main()
