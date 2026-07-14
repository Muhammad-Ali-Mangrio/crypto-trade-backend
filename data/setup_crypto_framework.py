import os
from pathlib import Path
import shutil

# === CONFIG ===
BASE_DIR = Path("data")  # where your BTC scripts are
TARGET_CURRENCIES = {
    "Ethereum": "ETHUSDT",
    "BinanceCoin": "BNBUSDT",
    "Cardano": "ADAUSDT",
    "Solana": "SOLUSDT",
    "Polkadot": "DOTUSDT",
    "Ripple": "XRPUSDT",
    "Dogecoin": "DOGEUSDT",
}

# === Utility: Read and Write Files ===
def read_text(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()

def write_text(file_path, text):
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(text)

# === Utility: Update Code References ===
def update_paths_and_references(code, ticker, currency_name):
    """Update all BTC references, dataset paths, and output dirs."""
    replacements = {
        "BTCUSDT": ticker,
        "Bitcoin": currency_name,
        "btc_": f"{ticker.lower().replace('usdt','')}_",
        "BTCUSDT_phase": f"{ticker}_phase",
    }

    # Fix dataset chaining to new folder hierarchy
    phase_patterns = [
        ("datasets/processed_phase1/BTCUSDT_phase1.parquet",
         f"datasets/processed/{currency_name}/{ticker}_phase1.parquet"),
        ("datasets/processed_phase2/BTCUSDT_phase2.parquet",
         f"datasets/processed/{currency_name}/{ticker}_phase2.parquet"),
        ("datasets/processed_phase4/BTCUSDT_phase4.parquet",
         f"datasets/processed/{currency_name}/{ticker}_phase4.parquet"),
        ("datasets/processed_phase6E/BTCUSDT_phase6E.parquet",
         f"datasets/processed/{currency_name}/{ticker}_phase6E.parquet"),
    ]

    for old, new in phase_patterns:
        code = code.replace(old, new)

    # Replace output directories
    code = code.replace("models/BTCUSDT_phase6E", f"models/{currency_name}/{ticker}_phase6E")
    code = code.replace("models/BTCUSDT_phase7_stage1", f"models/{currency_name}/{ticker}_phase7_stage1")

    # Generic processed folder adjustments
    code = code.replace("datasets/processed_phase", f"datasets/processed/{currency_name}/")

    # Final replacements
    for old, new in replacements.items():
        code = code.replace(old, new)

    return code


# === Main Generator Function ===
def create_currency_scripts(base_currency="Bitcoin", base_ticker="BTCUSDT"):
    print(f"🔍 Generating copies for: {', '.join(TARGET_CURRENCIES.keys())}")

    files_to_clone = [
        "create_features_btc_phase1.py",
        "create_features_btc_phase2.py",
        "create_features_btc_phase4.py",
        "create_features_btc_phase6E.py",
        "lstm_train_btc_phase6E.py",
        "lstm_train_btc_phase7_stage1.py",
        "hybrid_infer_btc_phase7_6E.py",
    ]

    for currency, ticker in TARGET_CURRENCIES.items():
        print(f"\n⚙️ Setting up {currency} ({ticker})...")

        for fname in files_to_clone:
            src_path = BASE_DIR / fname
            if not src_path.exists():
                print(f"⚠️ Missing source: {src_path}")
                continue

            dest_name = fname.replace("btc", ticker.lower().replace("usdt", ""))
            dest_path = BASE_DIR / currency / dest_name

            code = read_text(src_path)
            updated_code = update_paths_and_references(code, ticker, currency)
            write_text(dest_path, updated_code)

        print(f"✅ Completed setup for {currency}")

    print("\n🎉 All currency scripts generated successfully!")


# === Folder Setup (Datasets + Models) ===
def setup_directory_structure():
    print("📂 Setting up folder structure...")
    Path("datasets/raw").mkdir(parents=True, exist_ok=True)
    Path("datasets/processed").mkdir(parents=True, exist_ok=True)
    Path("models").mkdir(parents=True, exist_ok=True)

    for currency in TARGET_CURRENCIES.keys():
        Path(f"datasets/processed/{currency}").mkdir(parents=True, exist_ok=True)
        Path(f"models/{currency}").mkdir(parents=True, exist_ok=True)

    print("✅ Folder structure ready.")


# === Entry Point ===
if __name__ == "__main__":
    setup_directory_structure()
    create_currency_scripts()
