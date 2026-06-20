import streamlit as st
import pandas as pd
import joblib
import os


# Page Config

st.set_page_config(
    page_title="Turbofan Engine RUL Prediction",
    page_icon="✈️",
    layout="wide"
)


# Load Model

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model_path = os.path.join(BASE_DIR, "FD004_rul_model.pkl")

model = joblib.load(model_path)

# Title

st.title("Turbofan Engine RUL Prediction Remaining Useful Life Prediction")
st.markdown("Enter Engine Sensor Values and Predict Remaining Useful Life (RUL)")


# Input Section

st.subheader("Engine Sensor Inputs")

col1, col2 = st.columns(2)

with col1:

    cycle = st.number_input(
        "Cycle",
        min_value=0.0,
        value=100.0
    )

    sensor_11_ewm = st.number_input(
        "Sensor 11 EWM",
        value=0.0
    )

    sensor_11_roll_mean = st.number_input(
        "Sensor 11 Rolling Mean",
        value=0.0
    )

    sensor_14_roll_mean = st.number_input(
        "Sensor 14 Rolling Mean",
        value=0.0
    )

    sensor_6_roll_mean = st.number_input(
        "Sensor 6 Rolling Mean",
        value=0.0
    )

with col2:

    sensor_6_ewm = st.number_input(
        "Sensor 6 EWM",
        value=0.0
    )

    sensor_4_roll_mean = st.number_input(
        "Sensor 4 Rolling Mean",
        value=0.0
    )

    sensor_4_ewm = st.number_input(
        "Sensor 4 EWM",
        value=0.0
    )

    sensor_14_ewm = st.number_input(
        "Sensor 14 EWM",
        value=0.0
    )

    sensor_8_roll_mean = st.number_input(
        "Sensor 8 Rolling Mean",
        value=0.0
    )


# Prediction

if st.button("🚀 Predict RUL"):

    input_df = pd.DataFrame({
        "cycle": [cycle],
        "sensor_11_ewm": [sensor_11_ewm],
        "sensor_11_roll_mean": [sensor_11_roll_mean],
        "sensor_14_roll_mean": [sensor_14_roll_mean],
        "sensor_6_roll_mean": [sensor_6_roll_mean],
        "sensor_6_ewm": [sensor_6_ewm],
        "sensor_4_roll_mean": [sensor_4_roll_mean],
        "sensor_4_ewm": [sensor_4_ewm],
        "sensor_14_ewm": [sensor_14_ewm],
        "sensor_8_roll_mean": [sensor_8_roll_mean]
    })

    prediction = model.predict(input_df)[0]

    latest_rul = max(0, prediction)


    # Health Status Logic
   

    if latest_rul > 120:

        health = "🟢 Healthy"

        recommendation = """
        Engine is operating normally.
        No immediate maintenance required.
        Continue routine monitoring.
        """

    elif latest_rul > 60:

        health = "🟡 Warning"

        recommendation = """
        Engine health is degrading.
        Schedule inspection during the next maintenance cycle.
        Monitor sensor trends closely.
        """

    elif latest_rul > 30:

        health = "🟠 High Risk"

        recommendation = """
        Remaining useful life is limited.
        Maintenance should be planned soon.
        Avoid extended operation without inspection.
        """

    else:

        health = "🔴 Critical"

        recommendation = """
        Engine is approaching failure zone.
        Immediate maintenance is strongly recommended.
        Continued operation may increase failure risk.
        """

    # Results

    st.markdown("---")
    st.subheader("Prediction Results")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            label="Predicted RUL",
            value=f"{latest_rul:.0f} Cycles"
        )

    with col2:
        st.metric(
            label="Engine Status",
            value=health
        )

    # Status Color
    if "Healthy" in health:
        st.success(health)

    elif "Warning" in health:
        st.warning(health)

    elif "High Risk" in health:
        st.warning(health)

    else:
        st.error(health)

    st.info(recommendation)

    # Additional Warning Banner

    if latest_rul <= 30:
        st.error(
            "⚠️ Immediate maintenance required. Engine failure risk is high."
        )

    elif latest_rul <= 60:
        st.warning(
            "⚠️ Maintenance should be scheduled soon."
        )

    else:
        st.success(
            "✅ Engine condition is acceptable."
        )