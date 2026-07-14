import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px
import os
import re
from IPython.display import display, HTML  # For notebooks
import time
from huggingface_hub import InferenceClient

# --- Configuration ---
CSV_FILE = "crypto_10k_tweets_(2021_2022Nov).csv"
RESULTS_DIR = "interactive_results"
os.makedirs(RESULTS_DIR, exist_ok=True)

# --- Sentiment Mapping ---
SENTIMENT_MAP = {"Bullish": "Positive", "Bearish": "Negative", "Neutral": "Neutral"}
def map_sentiment(s):
    return SENTIMENT_MAP.get(s, "Neutral")

# --- Coin Detection ---
CURRENCIES = {
    "Bitcoin": ["bitcoin", "btc"],
    "Ethereum": ["ethereum", "eth"],
    "Binance": ["binance", "bnb"],
    "Cardano": ["cardano", "ada"],
    "XRP": ["xrp"],
    "Polkadot": ["polkadot", "dot"],
    "Dogecoin": ["dogecoin", "doge"],
    "Solana": ["solana", "sol"]
}

def detect_coin_mask(df, coin, keywords):
    patterns = [re.escape(k) for k in keywords]
    regex = r'\b(?:' + '|'.join(patterns) + r')\b|#(' + '|'.join(patterns) + r')|\$(' + '|'.join(patterns) + r')'
    content_mask = df["Content"].astype(str).str.contains(regex, case=False, na=False)
    return content_mask

# --- Load Dataset ---
print("📂 Loading dataset...")
try:
    df = pd.read_csv(
        CSV_FILE,
        engine="python",
        on_bad_lines="skip",
        encoding="utf-8",
        sep=","
    )
    if "Content" not in df.columns or "Date" not in df.columns or "Username" not in df.columns:
        raise ValueError("Missing required columns: 'Content', 'Date', or 'Username'.")
    df["Content"] = df["Content"].astype(str)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce", utc=True)
    df.dropna(subset=["Date", "Content"], inplace=True)
    print(f"✅ Loaded dataset with {len(df)} rows")
except Exception as e:
    print(f"❌ Error loading CSV: {e}")
    exit()

# --- Hugging Face Inference API Setup ---
print("⚡ Setting up Hugging Face Inference API...")
hf_token = os.environ.get("Cryptobert_API_KEY")
if not hf_token:
    raise ValueError("Please set your Hugging Face API key in environment variable HF_TOKEN")
client = InferenceClient(provider="hf-inference", api_key=hf_token)
print("✅ Hugging Face Inference Client ready")

# --- Function to classify texts in batches ---
def classify_texts(texts, model_name="ElKulako/cryptobert", batch_size=32, pause=0.5):
    results = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        try:
            batch_results = client.text_classification(batch, model=model_name)
            results.extend(batch_results)
        except Exception as e:
            print(f"⚠️ Error in batch {i}-{i+len(batch)}: {e}")
            results.extend([{"label": "Neutral", "score": 0.0}] * len(batch))
        time.sleep(pause)
    return results

currency_dfs = {}

# --- Sentiment Analysis & CSV Creation ---
for coin, keywords in CURRENCIES.items():
    print(f"\n🔎 Filtering {coin} tweets...")
    mask = detect_coin_mask(df, coin, keywords)
    sub_df = df[mask].copy()

    if sub_df.empty:
        print(f"⚠️ No tweets found for {coin}, skipping...")
        continue

    print(f"✅ Found {len(sub_df)} tweets for {coin}")

    # --- Classify using Hugging Face API ---
    texts = sub_df["Content"].tolist()
    results = classify_texts(texts)
    sub_df["sentiment"] = [r["label"] for r in results]
    sub_df["score"] = [r["score"] for r in results]
    sub_df["sentiment_std"] = sub_df["sentiment"].map(map_sentiment)

    # Save per-coin CSV
    out_csv = os.path.join(RESULTS_DIR, f"{coin}_sentiment.csv")
    sub_df.to_csv(out_csv, index=False)
    print(f"📂 Saved results → {out_csv}")

    currency_dfs[coin] = sub_df

# --- Plotting Functions ---
def plot_currency_analysis(cur, data, window=3):
    print(f"\n🎨 Generating interactive dashboard for {cur}...")
    pie_data = data["sentiment_std"].value_counts().reset_index()
    pie_data.columns = ["sentiment_std", "count"]

    grouped = data.groupby([data["Date"].dt.floor("H"), "sentiment_std"]).size().reset_index(name="count")
    grouped.rename(columns={'Date': 'Hourly_Date'}, inplace=True)
    grouped = grouped.sort_values("Hourly_Date")
    grouped["rolling_avg"] = grouped.groupby("sentiment_std")["count"].transform(lambda x: x.rolling(window=window, min_periods=1).mean())

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=[f"Overall Sentiment Distribution", f"Sentiment Trend (Rolling {window}-Hour Avg)"],
        specs=[[{"type": "domain"}, {"type": "xy"}]]
    )
    fig.add_trace(go.Pie(labels=pie_data["sentiment_std"], values=pie_data["count"], hole=0.4,
                         marker_colors=['#2ECC71', '#E74C3C', '#F39C12']), row=1, col=1)
    for sentiment in grouped["sentiment_std"].unique():
        subset = grouped[grouped["sentiment_std"] == sentiment]
        fig.add_trace(go.Scatter(x=subset["Hourly_Date"], y=subset["rolling_avg"],
                                 mode="lines", name=f"{sentiment} Trend", line=dict(width=3)), row=1, col=2)
    fig.update_layout(title_text=f"<b>{cur} Sentiment Analysis Dashboard</b>", template="plotly_white", height=500)
    output_html = os.path.join(RESULTS_DIR, f"{cur}_sentiment_dashboard.html")
    fig.write_html(output_html)
    print(f"💾 Saved interactive dashboard → {output_html}")
    return output_html

def compare_currencies(currency_dfs, selected_currencies, freq="H", window=3):
    print(f"\n🎨 Generating interactive comparison charts for {', '.join(selected_currencies)}...")
    dfs = {c: currency_dfs[c] for c in selected_currencies if c in currency_dfs}
    if not dfs:
        print("⚠️ No data found for the selected currencies.")
        return

    fig_dist = go.Figure()
    for cur, data in dfs.items():
        counts = data["sentiment_std"].value_counts().reindex(["Positive", "Negative", "Neutral"], fill_value=0)
        fig_dist.add_trace(go.Bar(x=counts.index, y=counts.values, name=cur))
    fig_dist.update_layout(title="<b>Sentiment Distribution Comparison</b>", barmode="group",
                           xaxis_title="Sentiment", yaxis_title="Tweet Count", template="plotly_white")
    output_html_dist = os.path.join(RESULTS_DIR, "comparison_distribution.html")
    fig_dist.write_html(output_html_dist)
    print(f"💾 Saved interactive distribution comparison → {output_html_dist}")

    fig_time = go.Figure()
    for cur, data in dfs.items():
        tmp = data.copy()
        grouped = tmp.groupby([tmp["Date"].dt.floor(freq), "sentiment_std"]).size().reset_index(name="count")
        grouped.rename(columns={'Date': 'Time_Period'}, inplace=True)
        grouped["rolling_avg"] = grouped.groupby("sentiment_std")["count"].transform(lambda x: x.rolling(window=window, min_periods=1).mean())
        for sentiment in grouped["sentiment_std"].unique():
            subset = grouped[grouped["sentiment_std"] == sentiment]
            fig_time.add_trace(go.Scatter(x=subset["Time_Period"], y=subset["rolling_avg"],
                                          mode="lines", name=f"{cur} - {sentiment}", line=dict(width=2)))
    fig_time.update_layout(title=f"<b>Smoothed Sentiment Over Time Comparison ({freq} freq, {window}-period rolling avg)</b>",
                           xaxis_title="Date", yaxis_title="Smoothed Tweet Count", template="plotly_white")
    output_html_time = os.path.join(RESULTS_DIR, "comparison_time_series.html")
    fig_time.write_html(output_html_time)
    print(f"💾 Saved interactive time series comparison → {output_html_time}")

    return [output_html_dist, output_html_time]

def show_top_tweets(cur, data, n=5):
    top = data.sort_values("score", ascending=False).head(n)
    html = f"<h3>🔥 Top {n} Tweets for {cur} (Highest Confidence)</h3>"
    html += "<table style='width:100%; border-collapse: collapse;'>"
    html += "<tr style='background-color:#f2f2f2;'><th>Username</th><th>Content</th><th>Sentiment (Score)</th></tr>"
    for _, row in top.iterrows():
        color = 'green' if row['sentiment_std'] == 'Positive' else ('red' if row['sentiment_std'] == 'Negative' else 'orange')
        html += f"""
        <tr style='border-bottom: 1px solid #ddd;'>
            <td style='padding: 8px;'><b>@{row.get('Username', 'N/A')}</b></td>
            <td style='padding: 8px;'>{row['Content']}</td>
            <td style='padding: 8px; color:{color};'>
                {row['sentiment_std']} ({row['score']:.4f})
            </td>
        </tr>
        """
    html += "</table>"
    output_html = os.path.join(RESULTS_DIR, f"{cur}_top_tweets.html")
    with open(output_html, "w", encoding="utf-8") as f:
        f.write(f"<html><head><title>Top Tweets for {cur}</title></head><body>{html}</body></html>")
    print(f"💾 Saved top tweets HTML → {output_html}")
    return output_html

# --- Main Execution ---
all_output_files = []

# 1. Individual Currency Dashboards
for coin, df_data in currency_dfs.items():
    if not df_data.empty:
        html_file = plot_currency_analysis(coin, df_data)
        all_output_files.append(html_file)

# 2. Top Tweets HTML
for coin, df_data in currency_dfs.items():
    if not df_data.empty:
        html_file = show_top_tweets(coin, df_data)
        all_output_files.append(html_file)

# 3. Currency Comparison Charts
selected_for_comparison = [c for c in ["Bitcoin", "Ethereum", "Dogecoin"] if c in currency_dfs]
if len(selected_for_comparison) >= 2:
    comparison_files = compare_currencies(currency_dfs, selected_for_comparison[:2])
    all_output_files.extend(comparison_files)
else:
    print("\n⚠️ Not enough currencies processed for comparison chart.")

# 4. Summary markdown
summary_content = "# Sentiment Analysis Results\n\nThe following interactive HTML files have been generated:\n\n"
for f in all_output_files:
    summary_content += f"- [{os.path.basename(f)}]({f})\n"
summary_content += "\nThese files contain interactive Plotly graphs and top tweets tables."

with open(os.path.join(RESULTS_DIR, "summary.md"), "w") as f:
    f.write(summary_content)
print(f"Summary file created at {os.path.join(RESULTS_DIR, 'summary.md')}")
print("\n🎉 All processing complete.")
