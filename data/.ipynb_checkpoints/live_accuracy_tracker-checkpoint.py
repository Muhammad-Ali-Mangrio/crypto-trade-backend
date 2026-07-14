# live/live_accuracy_tracker.py
"""
Summarize predictions_log.csv to produce aggregated confidence stats.
"""
import os
import pandas as pd

LOG_FILE = "data/logs/predictions_log.csv"
OUT_SUM = "data/logs/live_accuracy_summary.csv"

def main():
    if not os.path.exists(LOG_FILE):
        print("❌ No predictions log found.")
        return
    df = pd.read_csv(LOG_FILE, parse_dates=["timestamp"])
    if df.empty:
        print("❌ Log empty.")
        return
    df["confidence_pct"] = pd.to_numeric(df["confidence_pct"], errors="coerce")
    group_cols = ["symbol","horizon"]
    agg = df.groupby(group_cols).agg(
        mean_conf=("confidence_pct","mean"),
        median_conf=("confidence_pct","median"),
        last_conf=("confidence_pct", lambda x: x.dropna().iloc[-1] if len(x.dropna())>0 else None),
        count=("confidence_pct","count"),
        latest_ts=("timestamp","max")
    ).reset_index()
    for c in ["mean_conf","median_conf","last_conf"]:
        if c in agg.columns:
            agg[c] = agg[c].round(2)
    print("\n📊 Live Accuracy Summary:\n")
    print(agg)
    os.makedirs(os.path.dirname(OUT_SUM), exist_ok=True)
    agg.to_csv(OUT_SUM, index=False)
    print(f"\n✅ Summary saved to {OUT_SUM}")

if __name__ == "__main__":
    main()
