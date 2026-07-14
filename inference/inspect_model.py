import tensorflow as tf
import joblib
from pathlib import Path

SYMBOL = "BNBUSDT"
PHASE = "phase6E"   # <- change to phase7S for 1h model

MODEL_DIR = Path(f"models/{SYMBOL}/{SYMBOL}_phase6E")

def inspect():
    model_path = MODEL_DIR / "best_model.h5"
    print("\nLoading:", model_path)

    try:
        model = tf.keras.models.load_model(str(model_path), compile=False)
    except Exception as e:
        print("Load error (maybe positional encoding missing)\n", e)
        # try again with custom PE
        from inference.infer_dot_api import PositionalEncoding
        model = tf.keras.models.load_model(str(model_path), compile=False,
                                           custom_objects={"PositionalEncoding": PositionalEncoding})
    print("\n--- MODEL SUMMARY ---\n")
    model.summary()

if __name__ == "__main__":
    inspect()
