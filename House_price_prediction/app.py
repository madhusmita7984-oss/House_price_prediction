import os
import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = os.path.join("model", "price.pkl")

st.set_page_config(page_title="Bangalore House Price Predictor", layout="centered")
st.title("Bangalore House Price Prediction")

if not os.path.exists(MODEL_PATH):
    st.error("Model file not found. Run `python main.py` first to generate `model/price.pkl`.")
    st.stop()

artifact = joblib.load(MODEL_PATH)
pipe = artifact["pipeline"]
features = artifact["features"]
locations = artifact["locations"]

st.caption(f"Active Model: **{artifact['best_model_name']}**")

with st.form("predict_form"):
    input_data = {}
    input_data["location"] = st.selectbox("Location", locations)

    if "area" in features:
        input_data["area"] = st.number_input("Area (sq. ft.)", min_value=300, max_value=20000, value=1200, step=50)
    if "bedrooms" in features:
        input_data["bedrooms"] = st.number_input("Bedrooms (BHK)", min_value=1, max_value=10, value=2, step=1)
    if "bathrooms" in features:
        input_data["bathrooms"] = st.number_input("Bathrooms", min_value=1, max_value=10, value=2, step=1)
    if "property_age" in features:
        input_data["property_age"] = st.number_input("Property Age (years)", min_value=0, max_value=100, value=5, step=1)

    submitted = st.form_submit_button("Estimate Price")

if submitted:
    row = pd.DataFrame([input_data])[features]
    pred = pipe.predict(row)[0]
    st.success(f"Estimated Price: **₹ {pred:,.2f} Lakhs**")

with st.expander("Model Comparison Metrics"):
    st.dataframe(pd.DataFrame(artifact["metrics"]), use_container_width=True)
