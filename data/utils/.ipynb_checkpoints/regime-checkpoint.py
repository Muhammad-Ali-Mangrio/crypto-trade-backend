# data/utils/regime.py
"""
Regime detection utilities.
Provides detect_regime(df) which returns an integer regime column 'regime'
based on rolling volatility, momentum and correlation to BTC signals.
"""

import numpy as np
import pandas as pd

def detect_regime(df, anchor_close="15m_close", vol_window=24, mom_window=8):
    """
    Simple regime detector that returns:
      0 = sideways/low-vol
      1 = trending/high-vol (directional)
      2 = strong-up (bull)
      3 = strong-down (bear)
    Adds 'regime' column and returns df copy.
    """
    df = df.copy()
    price = df[anchor_close]
    # rolling volatility (std of returns)
    ret = price.pct_change().fillna(0)
    df["vol_rolling"] = ret.rolling(vol_window, min_periods=1).std().fillna(0)
    df["mom"] = price.pct_change(mom_window).fillna(0)
    # zscore vol
    v_mean = df["vol_rolling"].rolling(vol_window*4, min_periods=1).mean().fillna(0)
    v_std = df["vol_rolling"].rolling(vol_window*4, min_periods=1).std().fillna(1e-9)
    df["vol_z"] = (df["vol_rolling"] - v_mean) / (v_std + 1e-9)
    # regime rules (simple thresholds tuned empirically)
    regimes = []
    for i in range(len(df)):
        volz = float(df["vol_z"].iat[i])
        mom = float(df["mom"].iat[i])
        if volz < 0.5:
            regimes.append(0)  # low vol / sideways
        else:
            if mom > 0.008:
                regimes.append(2)  # strong up
            elif mom < -0.008:
                regimes.append(3)  # strong down
            else:
                regimes.append(1)  # trending but not extreme
    df["regime"] = pd.Series(regimes, index=df.index).astype(int)
    return df
