import streamlit as st
import joblib
import pandas as pd
import numpy as np

# Load model and features
model = joblib.load("fd002_dashboard_model.pkl")
feature_columns = joblib.load("fd002_dashboard_features.pkl")

st.set_page_config(
    page_title="Turbofan Engine RUL Prediction",
    page_icon="✈️",
    layout="centered"
)

st.title("Turbofan Engine RUL Prediction")
st.write("Enter sensor values to predict Remaining Useful Life (RUL)")

st.markdown("---")

user_data = {}

for feature in feature_columns:
    user_data[feature] = st.number_input(
        feature,
        value=0.0,
        format="%.4f"
    )

if st.button("Predict RUL"):

    input_df = pd.DataFrame(
        [user_data],
        columns=feature_columns
    )

    prediction = model.predict(input_df)[0]

    st.success(f"Predicted RUL: {prediction:.2f} Cycles")

    # Risk Classification
    if prediction > 100:
        risk = "🟢 LOW RISK"
        color = "green"

    elif prediction > 50:
        risk = "🟡 MEDIUM RISK"
        color = "orange"

    else:
        risk = "🔴 HIGH RISK"
        color = "red"

    st.markdown(
        f"""
        <h2 style='color:{color};'>
        {risk}
        </h2>
        """,
        unsafe_allow_html=True
    )

    st.markdown("---")

    st.write("### Maintenance Recommendation")

    if prediction > 100:
        st.success(
            "Engine is healthy. Continue normal monitoring."
        )

    elif prediction > 50:
        st.warning(
            "Schedule maintenance inspection soon."
        )

    else:
        st.error(
            "Immediate maintenance recommended."
        )