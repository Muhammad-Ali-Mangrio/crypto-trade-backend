import sys
import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

# Ensure inference module can be imported
sys.path.append(os.path.abspath("inference"))
try:
    from infer_eth_api import run_eth_inference, run_any_inference, fetch_history
except Exception as e:
    # Log the error
    with open("import_error.log", "w") as f:
        f.write(str(e))
    
    print(f"Error importing inference module: {e}")
    # Mock function for development if import fails
    def run_eth_inference():
        return {
            "current_price": 3245.50,
            "predicted_prices": {
                "1h": 3280.20,
                "6h": 3350.00,
                "12h": 3410.75,
                "24h": 3500.00
            },
            "deltas": {
                "1h": 0.0107,
                "6h": 0.032,
                "12h": 0.051,
                "24h": 0.078
            },
            "probabilities": {
                "1h": 0.85,
                "6h": 0.75,
                "12h": 0.70,
                "24h": 0.65
            },
            "raw_outputs": {}
        }

import csv
import json

ACCURACY_CACHE = {}

def load_accuracy_data():
    global ACCURACY_CACHE
    ACCURACY_CACHE = {}
    
    # Load Phase 7S (1h)
    p7_path = "reports/phase7S_summary.csv"
    if os.path.exists(p7_path):
        try:
            with open(p7_path, "r") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    coin = row["coin"]
                    acc = float(row["test_acc"])
                    if coin not in ACCURACY_CACHE: ACCURACY_CACHE[coin] = {}
                    ACCURACY_CACHE[coin]["1h"] = acc * 100 # Convert to percentage
        except Exception as e:
            print(f"Error loading phase7S summary: {e}")

    # Load Phase 6E (6h, 12h, 24h)
    p6_path = "reports/phase6E_summary.csv"
    if os.path.exists(p6_path):
        try:
            with open(p6_path, "r") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    coin = row["coin"]
                    # test_acc is a JSON string of a list
                    acc_list = json.loads(row["test_acc"])
                    if coin not in ACCURACY_CACHE: ACCURACY_CACHE[coin] = {}
                    # Assuming indices 0=6h, 1=12h, 2=24h which matches typical horizons
                    if len(acc_list) >= 1: ACCURACY_CACHE[coin]["6h"] = acc_list[0] * 100
                    if len(acc_list) >= 2: ACCURACY_CACHE[coin]["12h"] = acc_list[1] * 100
                    if len(acc_list) >= 3: ACCURACY_CACHE[coin]["24h"] = acc_list[2] * 100
        except Exception as e:
            print(f"Error loading phase6E summary: {e}")

# Initial load
load_accuracy_data()

app = FastAPI(title="Crypto Price Prediction API")


# Configure CORS
origins = [
    "http://localhost:5173",  # Vite default port
    "http://localhost:8080",  # Alternative Vite port
    "http://localhost:3000",
    "https://hansbau-home.de",
    "https://www.hansbau-home.de",
    "*"
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class PriceData(BaseModel):
    current_price: float
    predicted_prices: dict
    deltas: dict
    probabilities: dict
    raw_outputs: dict
    history: list[dict] | None = None
    error: str | None = None

@app.get("/")
def read_root():
    return {"status": "ok", "message": "Crypto Prediction API is running"}

@app.get("/api/predict/{symbol}", response_model=PriceData)
def get_prediction(symbol: str):
    """
    Run inference for a specific coin (e.g., eth, btc, sol) and return predictions.
    """
    # Normalize symbol
    symbol_upper = symbol.upper()
    # Map common names to pairs if needed, or just append USDT
    if not symbol_upper.endswith("USDT"):
        symbol_pair = f"{symbol_upper}USDT"
    else:
        symbol_pair = symbol_upper

    try:
        # We reuse run_eth_inference but we need to inject the symbol. 
        # Since run_eth_inference is hardcoded, we will modify it or pass an arg.
        # Check if we can modify run_eth_inference first? 
        # Actually, let's look at api.py imports. It imports `run_eth_inference`.
        # I need to modify `infer_eth_api.py` to accept a symbol first.
        # But for now, let's assume I will fix that next.
        result = run_any_inference(symbol_pair)
        return result
    except Exception as e:
        return {
            "error": str(e),
            "current_price": 0.0,
            "predicted_prices": {},
            "deltas": {},
            "probabilities": {},
            "raw_outputs": {}
        }

@app.get("/api/accuracy/{symbol}")
def get_accuracy(symbol: str):
    """
    Get historical accuracy metrics for a specific coin.
    """
    symbol_upper = symbol.upper()
    if not symbol_upper.endswith("USDT"):
        symbol_pair = f"{symbol_upper}USDT"
    else:
        symbol_pair = symbol_upper
        
    return ACCURACY_CACHE.get(symbol_pair, {
        "1h": 0, "6h": 0, "12h": 0, "24h": 0
    })

@app.get("/api/history/{symbol}")
def get_price_history(symbol: str, interval: str = "1h", limit: int = 24):
    """
    Get historical price data with configurable interval and limit.
    """
    # Import fetch_history from inference module (need to ensure it's available)
    # We'll just define it or import if possible. To be safe, since imports are tricky 
    # with the sys.path hack, we'll try to import again or just duplicate the logic
    # if it was not exposed. 
    # ACTUALLY, api.py imports `run_any_inference`. We can expose `fetch_history` there 
    # or just import it alongside.
    try:
        from infer_eth_api import fetch_history
        
        symbol_upper = symbol.upper()
        if not symbol_upper.endswith("USDT"):
            symbol_pair = f"{symbol_upper}USDT"
        else:
            symbol_pair = symbol_upper
            
        return fetch_history(symbol_pair, interval, limit)
    except Exception as e:
        print(f"Error in history endpoint: {e}")
        return []

@app.get("/api/predict/eth", response_model=PriceData)
def get_eth_prediction():
    """
    Run inference for ETH and return predictions.
    """
    try:
        result = run_eth_inference()
        return result
    except Exception as e:
        return {
            "error": str(e),
            "current_price": 0.0,
            "predicted_prices": {},
            "deltas": {},
            "probabilities": {},
            "raw_outputs": {}
        }

if __name__ == "__main__":
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
