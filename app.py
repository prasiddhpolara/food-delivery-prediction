"""STEP 5: Streamlit dashboard.  Run with:  streamlit run app.py"""
import streamlit as st, pandas as pd, joblib
from utils import encode

st.set_page_config(page_title="Food Delivery Predictor", page_icon="🍔")
st.title("🍔 Food Delivery Time & Delay Prediction")

time_bundle = joblib.load("models/time_model.joblib")
delay_bundle = joblib.load("models/delay_model.joblib")

col1, col2 = st.columns(2)
with col1:
    distance = st.slider("Delivery distance (km)", 0.5, 15.0, 5.0, 0.5)
    prep = st.slider("Preparation time (min)", 5, 30, 15)
    rider_age = st.slider("Rider age", 20, 45, 30)
with col2:
    traffic = st.selectbox("Traffic level", ["Low", "Medium", "High"], index=2)
    weather = st.selectbox("Weather", ["Sunny", "Cloudy", "Foggy", "Rainy"], index=3)
    order_type = st.selectbox("Order type", ["Breakfast", "Lunch", "Snack", "Dinner"], index=3)
rating = st.slider("Rider rating", 3.5, 5.0, 4.5, 0.1)

if st.button("Predict"):
    row = pd.DataFrame([{"distance_km": distance, "prep_time_min": prep, "traffic": traffic,
                         "weather": weather, "order_type": order_type,
                         "rider_age": rider_age, "rider_rating": rating}])
    minutes = time_bundle["model"].predict(encode(row, time_bundle["columns"]))[0]
    prob = delay_bundle["model"].predict_proba(encode(row, delay_bundle["columns"]))[0][1]
    level = "Low 🟢" if prob < 0.33 else "Medium 🟡" if prob < 0.66 else "High 🔴"
    st.metric("Estimated delivery time", f"{minutes:.0f} minutes")
    st.metric("Delay risk", level, f"{prob:.0%} chance of being late", delta_color="off")