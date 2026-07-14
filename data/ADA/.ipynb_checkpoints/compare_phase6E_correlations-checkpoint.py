"""
Compare indicator correlations with 1h direction (dir_1h)
for BTCUSDT vs ADAUSDT Phase-6E datasets.
"""

import pandas as pd
import numpy as np

# --- Load data ---
btc = pd.read_parquet("datasets/processed/BTCUSDT/processed_phase6E/BTCUSDT_phase6E.parquet")
ada = pd.read_parquet("datasets/processed/ADAUSDT/processed_phase6E/ADAUSDT_phase6E.parquet")

# --- Select numeric feature columns ---
ignore_cols = [c for c in btc.columns if any(x in c for x in ["target_", "dir_", "future_", "direction_"])]
btc_feat = btc.drop(columns=ignore_cols, errors="ignore")
ada_feat = ada.drop(columns=ignore_cols, errors="ignore")

# --- Align indices and drop NaNs ---
btc_feat = btc_feat.fillna(method="ffill").fillna(method="bfill")
ada_feat = ada_feat.fillna(method="ffill").fillna(method="bfill")

btc_dir = btc["dir_1h"]
ada_dir = ada["dir_1h"]

# --- Compute Pearson correlation for each feature with dir_1h ---
def feature_correlations(df, y):
    corrs = {}
    for c in df.columns:
        if np.issubdtype(df[c].dtype, np.number):
            try:
                corrs[c] = np.corrcoef(df[c], y)[0, 1]
            except Exception:
                corrs[c] = np.nan
    s = pd.Series(corrs).dropna().sort_values(key=lambda x: abs(x), ascending=False)
    return s

btc_corr = feature_correlations(btc_feat, btc_dir)
ada_corr = feature_correlations(ada_feat, ada_dir)

# --- Merge results ---
compare = pd.DataFrame({
    "BTC_corr": btc_corr,
    "ADA_corr": ada_corr
}).fillna(0)
compare["abs_diff"] = (compare["BTC_corr"] - compare["ADA_corr"]).abs()
compare = compare.sort_values("abs_diff", ascending=False)

# --- Display summary ---
print("Top 15 features where BTC correlation > ADA correlation:")
print(compare.head(15))

print("\nAverage absolute correlation:")
print("BTC:", btc_corr.abs().mean())
print("ADA:", ada_corr.abs().mean())

# --- Optional: save full table ---
compare.to_csv("analysis/indicator_corr_diff.csv", index_label="feature")
print("\nFull comparison saved → analysis/indicator_corr_diff.csv")
