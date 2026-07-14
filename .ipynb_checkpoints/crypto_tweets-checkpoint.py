import os
import pandas as pd
import time
from huggingface_hub import InferenceClient

# ======================
# CONFIGURATION
# ======================
CSV_FILE = "crypto_10k_tweets_(2021_2022Nov).csv"
OUTPUT_FILE = "crypto_sentiment_results.csv"
BATCH_SIZE = 32
SLEEP_TIME = 1  # seconds between batches
#HF_TOKEN= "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"
# Set your Hugging Face token as environment variable before running
# os.environ["HF_TOKEN"] = "YOUR_HUGGINGFACE_API_TOKEN"

keywords = ["bitcoin", "ethereum", "binancecoin", "DOT", "dogecoin", "XRP", "ADA", "SOL"]

# ======================
# HUGGING FACE CLIENT
# ======================
client = InferenceClient(
    provider="hf-inference",
    api_key=os.environ["Cryptobert_API_KEY"]
)

# ======================
# HELPER FUNCTION
# ======================
def classify_texts(texts):
    """
    Calls CryptoBERT model via Hugging Face InferenceClient.
    Returns a list of sentiment labels.
    """
    labels = []
    for text in texts:
        try:
            result = client.text_classification(text, model="ElKulako/cryptobert")
            if result and len(result) > 0:
                labels.append(result[0]["label"])
            else:
                labels.append("UNKNOWN")
        except Exception as e:
            print(f"API error: {e}")
            labels.append("ERROR")
    return labels

# ======================
# LOAD DATA
# ======================
print("📂 Loading dataset...")
try:
    df = pd.read_csv(CSV_FILE, engine="python", on_bad_lines="skip", encoding="utf-8")
    print(f"✅ Loaded dataset with {len(df)} rows")
except Exception as e:
    print(f"Error reading CSV: {e}")
    exit()

# Detect text column
text_column = None
for col in df.columns:
    if col.lower() in ["content", "text", "tweet"]:
        text_column = col
        break

if not text_column:
    print("Error: No column found for tweet text")
    exit()

# ======================
# FILTER CRYPTO TWEETS
# ======================
mask = df[text_column].str.contains("|".join(keywords), case=False, na=False)
crypto_tweets = df[mask].copy()
print(f"✅ Found {len(crypto_tweets)} tweets for selected cryptocurrencies")

# ======================
# SENTIMENT ANALYSIS
# ======================
all_labels = []
num_batches = (len(crypto_tweets) + BATCH_SIZE - 1) // BATCH_SIZE
print(f"➡️ Processing {num_batches} batches ({BATCH_SIZE} tweets per batch)...")

for i in range(num_batches):
    start_idx = i * BATCH_SIZE
    end_idx = min(start_idx + BATCH_SIZE, len(crypto_tweets))
    batch_texts = crypto_tweets[text_column].iloc[start_idx:end_idx].tolist()
    
    batch_labels = classify_texts(batch_texts)
    all_labels.extend(batch_labels)
    
    print(f"➡️ Processed batch {i+1}/{num_batches} ({len(batch_texts)} tweets)")
    time.sleep(SLEEP_TIME)

# ======================
# SAVE RESULTS
# ======================
crypto_tweets["sentiment"] = all_labels
crypto_tweets.to_csv(OUTPUT_FILE, index=False, encoding="utf-8")
print(f"✅ Saved results to {OUTPUT_FILE}")
