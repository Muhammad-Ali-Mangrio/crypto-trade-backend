import streamlit as st
import plotly.graph_objects as go
import time
import sys
import os

sys.path.append(os.path.abspath("inference"))
from infer_eth_api import run_eth_inference

st.set_page_config(
    page_title="Crypto Price Prediction",
    layout="wide",
    page_icon="📈"
)

# Custom CSS Dark UI
st.markdown("""
<style>
    body {background-color: #030712;}
    .main {background-color: #030712;}
    .header-title {
        font-size: 34px;
        font-weight: 800;
        color: white;
        text-align: center;
        padding-top: 10px;
        margin-bottom: 20px;
    }
    .price-box {
        padding: 18px;
        border-radius: 12px;
        background: #0f172a;
        border: 1px solid #1e293b;
        text-align: center;
        margin-bottom: 10px;
    }
    .price-value {
        font-size: 32px;
        font-weight: 800;
        color: #00eaff;
    }
    .small-label {
        color: #9ca3af;
        font-size: 14px;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("<div class='header-title'>Crypto Price Prediction Dashboard</div>", unsafe_allow_html=True)

###############################################################
# RUN INFERENCE
###############################################################
with st.spinner("Fetching live data & running prediction models..."):
    time.sleep(0.5)
    result = run_eth_inference()

current_price = result["current_price"]
preds = result["predicted_prices"]
deltas = result["deltas"]
probs = result["probabilities"]

p1 = preds["1h"]
p6 = preds["6h"]
p12 = preds["12h"]
p24 = preds["24h"]

d1 = deltas["1h"]
d6 = deltas["6h"]
d12 = deltas["12h"]
d24 = deltas["24h"]

prob1 = probs["1h"] * 100
prob6 = probs["6h"] * 100
prob12 = probs["12h"] * 100
prob24 = probs["24h"] * 100

###############################################################
# DISPLAY CURRENT PRICE
###############################################################
st.markdown("<div class='price-box'><div class='small-label'>Current Price</div>", unsafe_allow_html=True)
st.markdown(f"<div class='price-value'>${current_price:,.2f}</div></div>", unsafe_allow_html=True)

###############################################################
# PREDICTIONS ROW
###############################################################
cols = st.columns(4)
labels = ["1h", "6h", "12h", "24h"]
price_vals = [p1, p6, p12, p24]
delta_vals = [d1, d6, d12, d24]

for i, col in enumerate(cols):
    with col:
        st.markdown("<div class='price-box'>", unsafe_allow_html=True)
        st.markdown(f"<div class='small-label'>{labels[i]} Prediction</div>", unsafe_allow_html=True)

        color = "#00eaff" if price_vals[i] >= current_price else "#ff0066"

        st.markdown(
            f"<div style='font-size:24px;font-weight:700;color:{color};'>${price_vals[i]:,.2f}</div>",
            unsafe_allow_html=True
        )

        st.markdown(
            f"<div class='small-label'>Δ {delta_vals[i]:+.4f}</div></div>",
            unsafe_allow_html=True
        )

###############################################################
# CONFIDENCE GRAPH (CALIBRATED PROBABILITY)
###############################################################
st.markdown("<br><div style='font-size:22px;font-weight:700;color:white;'>Calibrated Prediction Confidence</div>", unsafe_allow_html=True)
st.markdown("<div class='small-label'>Probability the price moves UP (after isotonic calibration)</div>", unsafe_allow_html=True)

conf_vals = [prob1, prob6, prob12, prob24]
display_vals = [v if v > 0.01 else 0.5 for v in conf_vals]

fig2 = go.Figure()
fig2.add_trace(go.Bar(
    x=["1h", "6h", "12h", "24h"],
    y=display_vals,
    text=[f"{v:.2f}%" for v in conf_vals],
    textposition='outside',
    marker=dict(color="#00eaff", line=dict(color="#00eaff", width=1))
))

fig2.update_layout(
    template=None,
    paper_bgcolor='#030712',
    plot_bgcolor='#030712',
    height=320,
    margin=dict(l=40, r=40, t=40, b=40),
    xaxis=dict(showgrid=False, color="#9ca3af"),
    yaxis=dict(showgrid=False, color="#9ca3af", range=[0, 100], title_text="Confidence (%)")
)

st.plotly_chart(fig2, use_container_width=True)

###############################################################
# RAW DEBUG
###############################################################
with st.expander("Debug Information (Raw Model Output)"):
    st.write(result)
