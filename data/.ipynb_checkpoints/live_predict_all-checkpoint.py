# live/live_predict_all.py
"""
Run live predictions for all symbols every INTERVAL_MINUTES.
"""
import time
from importlib import import_module
from datetime import datetime

SYMBOLS = ["BTCUSDT","ETHUSDT","BNBUSDT","XRPUSDT",
           "ADAUSDT","DOTUSDT","DOGEUSDT","SOLUSDT"]
INTERVAL_MINUTES = 15

infer_mod = import_module("data.lstm_infer")
predict_fn = getattr(infer_mod, "predict")

if __name__ == "__main__":
    print("🚀 Starting live predictions loop. CTRL+C to stop.")
    try:
        while True:
            print(f"\n⏱ Cycle start UTC: {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S')}")
            for s in SYMBOLS:
                try:
                    predict_fn(s)
                except Exception as e:
                    print(f"Error predicting {s}: {e}")
            print(f"\n✅ Cycle done. Sleeping {INTERVAL_MINUTES} minutes.")
            time.sleep(INTERVAL_MINUTES * 60)
    except KeyboardInterrupt:
        print("\n✋ Stopped.")
