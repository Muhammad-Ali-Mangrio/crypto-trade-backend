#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
# sentiment_analysis.py
import os
import requests
import pandas as pd
from tqdm import tqdm

# ============================================================
# CONFIG
# ============================================================
CSV_FILE = "crypto_10k_tweets_(2021_2022Nov).csv"
OUTPUT_FILE = "sentiment_results.csv"
MODEL_NAME = "ElKulako/cryptobert"

# Hardcode your HuggingFace API key
HF_API_KEY = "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"
API_URL = f"https://api-inference.huggingface.co/models/{MODEL_NAME}"
HEADERS = {"Authorization": f"Bearer {HF_API_KEY}"}

# ============================================================
# SAFE CSV LOADING
# ============================================================
def load_dataset(file_path):
    try:
        print(f"📂 Loading dataset (fast mode): {file_path}")
        return pd.read_csv(file_path, encoding="utf-8", on_bad_lines="skip")
    except Exception as e:
        print(f"⚠️ Fast read failed ({e}), retrying with Python engine...")
        return pd.read_csv(file_path, encoding="utf-8", on_bad_lines="skip", engine="python")

# ============================================================
# HUGGINGFACE API CALL
# ============================================================
def query_api(texts):
    """Send batch of texts to HuggingFace Inference API"""
    data = {"inputs": texts}
    response = requests.post(API_URL, headers=HEADERS, json=data)
    if response.status_code != 200:
        print(f"⚠️ API Error {response.status_code}: {response.text}")
        return None
    return response.json()

# ============================================================
# SENTIMENT MAPPING
# ============================================================
def map_sentiment(label):
    if label.lower() == "bullish":
        return "Positive"
    elif label.lower() == "bearish":
        return "Negative"
    else:
        return "Neutral"

# ============================================================
# PROCESS DATASET
# ============================================================
def process_dataset_in_chunks(file_path, chunk_size=50):  # smaller chunks for API
    df = load_dataset(file_path)

    possible_cols = ["Cleaned_Content", "content", "Content", "text", "tweet"]
    text_col = next((c for c in possible_cols if c in df.columns), None)
    if not text_col:
        raise ValueError(f"Dataset must contain one of {possible_cols}")

    print(f"✅ Using column: {text_col}")
    print(f"📂 Processing {len(df)} rows in chunks of {chunk_size}...")

    results = []
    for start in tqdm(range(0, len(df), chunk_size)):
        end = min(start + chunk_size, len(df))
        texts = df.iloc[start:end][text_col].astype(str).tolist()

        preds = query_api(texts)
        if preds is None:
            continue

        for i, prediction in enumerate(preds):
            if not prediction or not isinstance(prediction, list):
                continue
            top_pred = max(prediction, key=lambda x: x["score"])
            sentiment = top_pred["label"]
            score = top_pred["score"]
            sentiment_std = map_sentiment(sentiment)

            results.append({
                "text": texts[i],
                "sentiment": sentiment,
                "score": score,
                "sentiment_std": sentiment_std
            })

    results_df = pd.DataFrame(results)
    results_df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8")
    print(f"✅ Saved results to {OUTPUT_FILE}")

# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    process_dataset_in_chunks(CSV_FILE)
