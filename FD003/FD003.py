import streamlit as st
import pandas as pd
import joblib
import numpy as np


# LOAD MODEL


model = joblib.load("fd003_dashboard_model.pkl")
feature_columns = joblib.load("fd003_dashboard_features.pkl")



st.set_page_config(
    page_title="Turbofan Engine RUL Prediction",
    page_icon="✈️",
    layout="wide"
)

st.title("Turbofan Engine RUL Prediction Remaining Useful Life Prediction")
st.write("Enter Engine Sensor Values and Predict Remaining Useful Life (RUL)")


# USER INPUTS


st.subheader("Enter Sensor Values")

cycle = st.number_input("Cycle", value=100.0)

sensor_11_roll_mean = st.number_input("Sensor 11 Roll Mean", value=0.0)
sensor_14_roll_mean = st.number_input("Sensor 14 Roll Mean", value=0.0)
sensor_4_roll_mean = st.number_input("Sensor 4 Roll Mean", value=0.0)

sensor_11 = st.number_input("Sensor 11", value=0.0)
sensor_6 = st.number_input("Sensor 6", value=0.0)

sensor_17_ewm = st.number_input("Sensor 17 EWM", value=0.0)

sensor_9 = st.number_input("Sensor 9", value=0.0)

sensor_3_roll_mean = st.number_input("Sensor 3 Roll Mean", value=0.0)

sensor_11_ewm = st.number_input("Sensor 11 EWM", value=0.0)

# ==================================
# PREDICT BUTTON
# ==================================

if st.button("Predict RUL"):

    input_data = pd.DataFrame([{
        'cycle': cycle,
        'sensor_11_roll_mean': sensor_11_roll_mean,
        'sensor_14_roll_mean': sensor_14_roll_mean,
        'sensor_4_roll_mean': sensor_4_roll_mean,
        'sensor_11': sensor_11,
        'sensor_6': sensor_6,
        'sensor_17_ewm': sensor_17_ewm,
        'sensor_9': sensor_9,
        'sensor_3_roll_mean': sensor_3_roll_mean,
        'sensor_11_ewm': sensor_11_ewm
    }])

    prediction = model.predict(input_data)[0]

    st.success(f"Predicted Remaining Useful Life: {prediction:.2f} Cycles")

    # RISK LEVEL
    

    if prediction > 100:
        risk = "🟢 Low Risk"
    elif prediction > 50:
        risk = "🟡 Medium Risk"
    else:
        risk = "🔴 High Risk"

    st.subheader("Engine Health Status")
    st.write(risk)


    # PROGRESS BAR


    health_score = min(max(prediction, 0), 150)

    st.progress(int((health_score / 150) * 100))

    st.metric(
        label="Predicted RUL",
        value=f"{prediction:.2f}"
    )