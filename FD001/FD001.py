import streamlit as st
import pandas as pd
import numpy as np
import joblib


st.set_page_config(
    page_title="Turbofan Engine RUL Prediction",
    page_icon="✈️",
    layout="wide"
)


st.markdown("""
<style>

.main-title {
    font-size: 36px;
    font-weight: 700;
    color: white;
    margin-bottom: 5px;
    line-height: 1.2;
}

.sub-title {
    font-size: 17px;
    color: #b0b0b0;
    margin-bottom: 30px;
}

</style>
""", unsafe_allow_html=True)



st.markdown("""
<div class="main-title">
✈️ Turbofan Engine RUL Prediction
</div>

<div class="sub-title">
'Predict Remaining Useful Life (RUL) of the engine using important sensor values.'
</div>
""", unsafe_allow_html=True)



model = joblib.load(
    "final_compact_rul_model_FD001.pkl"
)


st.subheader("Enter Engine Sensor Values")

col1, col2 = st.columns(2)



with col1:

    cycle = st.number_input(
        "Engine Cycle Count",
        min_value=0.0,
        value=31.0
    )

    sensor_4 = st.number_input(
        "Sensor 4 Value",
        value=1400.0
    )

    sensor_11 = st.number_input(
        "Sensor 11 Value",
        value=47.0
    )



with col2:

    sensor_15 = st.number_input(
        "Sensor 15 Value",
        value=8.0
    )

    sensor_3 = st.number_input(
        "Sensor 3 Value",
        value=1585.0
    )

    sensor_9 = st.number_input(
        "Sensor 9 Value",
        value=9050.0
    )


input_data = pd.DataFrame({

    "cycle": [cycle],

    "sensor_4_roll_mean": [sensor_4],
    "sensor_4_ewm": [sensor_4],

    "sensor_15_roll_mean": [sensor_15],
    "sensor_15_ewm": [sensor_15],

    "sensor_11_roll_mean": [sensor_11],
    "sensor_11_ewm": [sensor_11],

    "sensor_3_ewm": [sensor_3],

    "sensor_2_roll_mean": [642.0],

    "sensor_9_ewm": [sensor_9]
})



if st.button("Predict Remaining Useful Life"):

    prediction = model.predict(input_data)[0]

    st.markdown("---")

    st.subheader("Prediction Result")


    col1, col2, col3 = st.columns(3)

   

    with col1:

        st.metric(
            label="Remaining Cycles",
            value=f"{prediction:.2f}"
        )


    with col2:

        if prediction > 120:
            health = "Healthy"

        elif prediction > 60:
            health = "Moderate"

        else:
            health = "Critical"

        st.metric(
            label="Engine Health",
            value=health
        )

    with col3:

        if prediction > 120:
            risk = "Low Risk"

        elif prediction > 60:
            risk = "Medium Risk"

        else:
            risk = "High Risk"

        st.metric(
            label="Failure Risk",
            value=risk
        )

    st.markdown("### Engine Health Score")

    health_score = min(
        max(prediction / 150, 0),
        1
    )

    st.progress(health_score)



    st.markdown("### Important Sensors Affecting Prediction")

    important_df = pd.DataFrame({
        "Sensor": [
            "Sensor 4",
            "Sensor 11",
            "Sensor 15",
            "Sensor 3",
            "Engine Cycle Count"
        ],

        "Impact": [
            "Very High",
            "High",
            "High",
            "Medium",
            "Very High"
        ]
    })

    st.dataframe(
        important_df,
        use_container_width=True
    )

   

    st.markdown("### Prediction Interpretation")

    if prediction > 120:

        st.success(
            "Engine is currently operating in a healthy condition "
            "with high remaining useful life."
        )

    elif prediction > 60:

        st.warning(
            "Engine shows moderate degradation. "
            "Maintenance inspection is recommended."
        )

    else:

        st.error(
            "Engine shows high degradation risk. "
            "Immediate maintenance is recommended."
        )


st.markdown("---")

st.caption(
    "Built using Feature Engineering, SHAP Explainability, "
    "and CatBoost/XGBoost models."
)