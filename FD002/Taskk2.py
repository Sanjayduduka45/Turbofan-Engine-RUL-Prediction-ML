import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
import shap
import matplotlib.pyplot as plt

# =====================================
# PAGE CONFIG
# =====================================

st.set_page_config(
    page_title="Aircraft Engine RUL Prediction",
    layout="wide"
)

st.title("✈️ Aircraft Engine Predictive Maintenance Dashboard")

# =====================================
# LOAD FILES
# =====================================

model = joblib.load("rul_model.pkl")
scaler = joblib.load("scaler.pkl")
feature_columns = joblib.load("feature_columns.pkl")

# =====================================
# SIDEBAR
# =====================================

st.sidebar.header("Upload Dataset")

uploaded_file = st.sidebar.file_uploader(
    "Upload Processed CSV",
    type=["csv"]
)

# =====================================
# MAIN LOGIC
# =====================================

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    st.subheader("Dataset Preview")

    st.dataframe(df.head())

    # =====================================
    # ENGINE SELECTION
    # =====================================

    engine_ids = sorted(df['engine_id'].unique())

    selected_engine = st.sidebar.selectbox(
        "Select Engine",
        engine_ids
    )

    engine_data = df[
        df['engine_id'] == selected_engine
    ].copy()

    # =====================================
    # SENSOR VISUALIZATION
    # =====================================

    sensor_cols = [
        col for col in engine_data.columns
        if 'sensor' in col and 'roll' not in col
    ]

    st.subheader("📈 Sensor Trends")

    selected_sensor = st.selectbox(
        "Choose Sensor",
        sensor_cols
    )

    fig_sensor = px.line(
        engine_data,
        x='cycle',
        y=selected_sensor,
        title=f"{selected_sensor} Trend"
    )

    st.plotly_chart(fig_sensor, use_container_width=True)

    # =====================================
    # FEATURE ENGINEERING
    # =====================================

    important_sensors = [
        'sensor_11',
        'sensor_12',
        'sensor_7',
        'sensor_4'
    ]

    for sensor in important_sensors:

        if sensor in engine_data.columns:

            engine_data[f'{sensor}_roll_mean'] = (

                engine_data.groupby('engine_id')[sensor]

                .rolling(window=5)

                .mean()

                .reset_index(level=0, drop=True)
            )

            engine_data[f'{sensor}_roll_std'] = (

                engine_data.groupby('engine_id')[sensor]

                .rolling(window=5)

                .std()

                .reset_index(level=0, drop=True)
            )

            engine_data[f'{sensor}_lag1'] = (

                engine_data.groupby('engine_id')[sensor]

                .shift(1)
            )

            engine_data[f'{sensor}_diff'] = (

                engine_data.groupby('engine_id')[sensor]

                .diff()
            )

    engine_data.dropna(inplace=True)

    # =====================================
    # PREPARE FEATURES
    # =====================================

    drop_cols = [
        'engine_id',
        'cycle',
        'RUL',
        'max_cycle'
    ]

    existing_drop_cols = [
        col for col in drop_cols
        if col in engine_data.columns
    ]

    X = engine_data.drop(columns=existing_drop_cols)

    # =====================================
    # MATCH TRAIN FEATURES
    # =====================================

    for col in feature_columns:

        if col not in X.columns:
            X[col] = 0

    X = X[feature_columns]

    # =====================================
    # SCALING
    # =====================================

    X_scaled = scaler.transform(X)

    # =====================================
    # PREDICTION
    # =====================================

    predictions = model.predict(X_scaled)

    engine_data['Predicted_RUL'] = predictions

    latest_rul = int(predictions[-1])

    # =====================================
    # HEALTH STATUS
    # =====================================

    if latest_rul > 100:

        health = "🟢 Healthy"

        recommendation = "No maintenance needed"

        gauge_color = "green"

    elif latest_rul > 50:

        health = "🟠 Warning"

        recommendation = "Schedule inspection"

        gauge_color = "orange"

    else:

        health = "🔴 Critical"

        recommendation = "Immediate maintenance required"

        gauge_color = "red"

    # =====================================
    # METRICS
    # =====================================

    st.subheader("📊 Engine Health")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Predicted RUL",
            latest_rul
        )

    with col2:
        st.metric(
            "Health Status",
            health
        )

    with col3:
        st.metric(
            "Recommendation",
            recommendation
        )

    # =====================================
    # GAUGE CHART
    # =====================================

    gauge = go.Figure(go.Indicator(

        mode="gauge+number",

        value=latest_rul,

        title={'text': "Remaining Useful Life"},

        gauge={

            'axis': {'range': [0, 150]},

            'bar': {'color': gauge_color}
        }
    ))

    st.plotly_chart(gauge, use_container_width=True)

    # =====================================
    # RUL TREND
    # =====================================

    st.subheader("📉 Predicted RUL Trend")

    fig_rul = px.line(
        engine_data,
        x='cycle',
        y='Predicted_RUL'
    )

    st.plotly_chart(fig_rul, use_container_width=True)

    # =====================================
    # FEATURE IMPORTANCE
    # =====================================

    if hasattr(model, "feature_importances_"):

        importance_df = pd.DataFrame({

            'Feature': feature_columns,

            'Importance': model.feature_importances_
        })

        importance_df = importance_df.sort_values(
            by='Importance',
            ascending=False
        ).head(10)

        st.subheader("🔥 Feature Importance")

        fig_imp = px.bar(
            importance_df,
            x='Importance',
            y='Feature',
            orientation='h'
        )

        st.plotly_chart(fig_imp, use_container_width=True)

    # =====================================
    # SHAP EXPLAINABILITY
    # =====================================

    st.subheader("🧠 SHAP Explainability")

    sample_data = X_scaled[:100]

    explainer = shap.TreeExplainer(model)

    shap_values = explainer.shap_values(sample_data)

    fig, ax = plt.subplots()

    shap.summary_plot(
        shap_values,
        sample_data,
        feature_names=feature_columns,
        show=False
    )

    st.pyplot(fig)

    # =====================================
    # DOWNLOAD BUTTON
    # =====================================

    csv = engine_data.to_csv(index=False).encode('utf-8')

    st.download_button(
        label="⬇️ Download Predictions",
        data=csv,
        file_name='predictions.csv',
        mime='text/csv'
    )

else:

    st.info("Upload processed engine dataset.")