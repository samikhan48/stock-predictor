import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import joblib
import json
import matplotlib.pyplot as plt

# Page settings - must be FIRST streamlit command
st.set_page_config(
    page_title="Stock Direction Predictor",
    page_icon="📈",
    layout="wide"
)

# Load models
from xgboost import XGBClassifier   # ← Add this import at top of file

@st.cache_resource
def load_models():
    lr  = joblib.load('model_logistic.pkl')       # joblib is fine for sklearn
    rf  = joblib.load('model_random_forest.pkl')  # joblib is fine for sklearn

    # ← XGBoost uses its own loader
    xgb = XGBClassifier()
    xgb.load_model('model_xgboost.json')

    sc  = joblib.load('scaler.pkl')

    with open('feature_cols.json', 'r') as f:
        cols = json.load(f)

    return lr, rf, xgb, sc, cols

model_lr, model_rf, model_xgb, scaler, feature_cols = load_models()


def compute_rsi(series, period=14):
    delta = series.diff()
    gain = delta.copy()
    loss = delta.copy()
    gain[gain < 0] = 0
    loss[loss > 0] = 0
    loss = loss.abs()
    avg_gain = gain.rolling(window=period).mean()
    avg_loss = loss.rolling(window=period).mean()
    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    return rsi

def prepare_features(df):
    df['SMA_10']            = df['Close'].rolling(10).mean()
    df['SMA_20']            = df['Close'].rolling(20).mean()
    df['Price_above_SMA10'] = (df['Close'] > df['SMA_10']).astype(int)
    df['Price_above_SMA20'] = (df['Close'] > df['SMA_20']).astype(int)
    df['Daily_Return']      = df['Close'].pct_change()
    df['Volatility_5']      = df['Daily_Return'].rolling(5).std()
    df['Volatility_10']     = df['Daily_Return'].rolling(10).std()
    df['RSI_14']            = compute_rsi(df['Close'])
    df['Momentum_5']        = df['Close'] - df['Close'].shift(5)
    df['Momentum_10']       = df['Close'] - df['Close'].shift(10)
    df['Volume_MA10']       = df['Volume'].rolling(10).mean()
    df['Volume_Spike']      = (df['Volume'] > df['Volume_MA10']).astype(int)
    df.dropna(inplace=True)
    return df

# Title
st.title("📈 Stock Direction Predictor")
st.markdown("##### Predict tomorrow's stock movement using ML")
st.divider()

# Sidebar - user inputs
st.sidebar.header("⚙️ Settings")

ticker = st.sidebar.text_input(
    "Enter Stock Ticker",
    value="RELIANCE.NS",
    help="Example: RELIANCE.NS, TCS.NS, INFY.NS, AAPL"
)

period = st.sidebar.selectbox(
    "Data Period",
    options=["6mo", "1y", "2y"],
    index=1
)

predict_btn = st.sidebar.button("🔮 Predict", use_container_width=True)

if predict_btn:
    with st.spinner("Fetching data and running models..."):

        # Fetch data
        df = yf.download(ticker, period=period, interval="1d", auto_adjust=True)

        # ← ADD THIS LINE RIGHT HERE
        df.columns = df.columns.get_level_values(0)

        if df.empty:
            st.error("❌ Could not fetch data. Check the ticker symbol.")
        else:
            df = prepare_features(df)

            # Get latest row for prediction
            latest = df[feature_cols].iloc[[-1]]
            latest_scaled = scaler.transform(latest)

            # Predictions from all 3 models
            pred_lr  = model_lr.predict(latest_scaled)[0]
            pred_rf  = model_rf.predict(latest_scaled)[0]
            pred_xgb = model_xgb.predict(latest_scaled)[0]

            # Confidence (probability)
            prob_lr  = model_lr.predict_proba(latest_scaled)[0][pred_lr]
            prob_rf  = model_rf.predict_proba(latest_scaled)[0][pred_rf]
            prob_xgb = model_xgb.predict_proba(latest_scaled)[0][pred_xgb]

            label = {1: "UP ⬆️", 0: "DOWN ⬇️"}
            color = {1: "green", 0: "red"}

            # --- Display Section ---
            st.subheader(f"Results for: {ticker.upper()}")

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric("Logistic Regression",
                          label[pred_lr],
                          f"{prob_lr*100:.1f}% confidence")

            with col2:
                st.metric("🌲 Random Forest (Best)",
                          label[pred_rf],
                          f"{prob_rf*100:.1f}% confidence")

            with col3:
                st.metric("⚡ XGBoost",
                          label[pred_xgb],
                          f"{prob_xgb*100:.1f}% confidence")

            st.divider()

            # Price Chart
            st.subheader("📊 Recent Price Chart (Last 60 Days)")
            fig, ax = plt.subplots(figsize=(12, 4))
            ax.plot(df['Close'].tail(60), label='Close Price', color='royalblue')
            ax.plot(df['SMA_10'].tail(60), label='SMA 10', color='orange', linestyle='--')
            ax.plot(df['SMA_20'].tail(60), label='SMA 20', color='red', linestyle='--')
            ax.set_xlabel("Date")
            ax.set_ylabel("Price")
            ax.legend()
            ax.grid(alpha=0.3)
            st.pyplot(fig)

            # RSI Chart
            st.subheader("📉 RSI Indicator")
            fig2, ax2 = plt.subplots(figsize=(12, 2.5))
            ax2.plot(df['RSI_14'].tail(60), color='purple')
            ax2.axhline(70, color='red',   linestyle='--', alpha=0.7, label='Overbought (70)')
            ax2.axhline(30, color='green', linestyle='--', alpha=0.7, label='Oversold (30)')
            ax2.set_ylabel("RSI")
            ax2.legend()
            ax2.grid(alpha=0.3)
            st.pyplot(fig2)

st.divider()
st.caption("⚠️ Disclaimer: This is for educational purposes only. Not financial advice.")