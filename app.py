"""Streamlit research dashboard. It never places orders."""
import json

import joblib
import streamlit as st

from bot import config
from bot.cleaning import clean_market_data
from bot.data import download_fundamentals, download_market
from bot.features import build_features
from bot.portfolio import allocate

st.title("Adaptive ML Trading Bot")
st.caption("Research output only. Not financial advice. No orders are placed.")

model_path = config.ARTIFACT_DIR / "model.joblib"
if not model_path.exists():
    st.error("No trained model found. Run: python train.py")
    st.stop()

min_probability = st.slider("Minimum probability", 0.50, 0.80, config.MIN_PROBABILITY, 0.01)
max_weight = st.slider("Maximum position weight", 0.02, 0.25, config.MAX_WEIGHT, 0.01)

if st.button("Refresh market data"):
    bundle = joblib.load(model_path)  # only load files you trained yourself
    clean, _ = clean_market_data(download_market(config.TICKERS, period="6mo"))
    fundamentals = None
    if set(config.FUNDAMENTAL_FEATURES) & set(bundle["features"]):
        fundamentals = download_fundamentals()
    data = build_features(clean, fundamentals)
    latest = data[data["Date"] == data["Date"].max()]
    st.session_state["signals"] = latest.assign(
        probability=bundle["model"].predict_proba(latest[bundle["features"]])[:, 1])

if "signals" in st.session_state:
    signals = st.session_state["signals"]
    st.write("Data as of", signals["Date"].max().date())
    weights = allocate(signals, min_probability, max_weight)
    if weights.empty:
        st.info("No stock passes the threshold. The research portfolio is all cash.")
    else:
        table = signals.set_index("Ticker").loc[weights.index, ["probability", "vol_20d"]]
        st.dataframe(table.assign(weight=weights))
        st.write(f"Cash: {max(0.0, 1 - weights.sum()):.1%}")

metrics_path = config.ARTIFACT_DIR / "metrics.json"
if metrics_path.exists():
    with st.expander("Validation metrics"):
        st.json(json.loads(metrics_path.read_text()))
