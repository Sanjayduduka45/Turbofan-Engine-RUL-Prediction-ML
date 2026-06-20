# Aircraft Engine Health Monitoring and Remaining Useful Life Prediction (FD002)

## Project Overview

This project is developed as part of my Data Science and Machine Learning learning journey. The main objective of this project is to predict the Remaining Useful Life (RUL) of aircraft turbofan engines using Machine Learning techniques.

Predictive maintenance is very important in the aviation industry because unexpected engine failures can cause safety risks and high maintenance costs. By analyzing engine sensor data, the model can estimate how many operational cycles are left before an engine is likely to fail.

The project uses the NASA CMAPSS FD002 dataset, which contains engine sensor readings collected under different operating conditions and fault modes.

---

## Problem Statement

Aircraft engines gradually degrade over time. It is difficult to determine the exact health condition of an engine using manual inspection alone.

The goal of this project is to build a machine learning model that can:

* Analyze engine sensor readings
* Learn degradation patterns
* Predict Remaining Useful Life (RUL)
* Support predictive maintenance decisions

---

## Dataset

Dataset: NASA CMAPSS FD002

The dataset contains:

* Engine ID
* Operational cycle number
* Three operational settings
* Multiple engine sensor measurements
* Remaining Useful Life (RUL) target variable

The FD002 dataset includes multiple operating conditions and fault modes, making the prediction task more challenging.

---

## Project Workflow

### 1. Data Preprocessing

* Loaded training and testing datasets
* Assigned column names
* Removed unnecessary columns
* Generated RUL labels for training data
* Handled missing values

### 2. Feature Engineering

Several advanced features were created to improve model performance:

* Rolling Mean Features
* Rolling Standard Deviation Features
* Lag Features
* Difference Features
* Exponential Moving Average (EWM) Features
* Operating Condition Clusters

### 3. Model Training

Multiple machine learning models were trained and compared:

* Random Forest Regressor
* Extra Trees Regressor
* XGBoost Regressor
* LightGBM Regressor
* CatBoost Regressor

### 4. Hyperparameter Tuning

RandomizedSearchCV was used to find the best parameters for the top-performing model.

### 5. Feature Selection

Feature importance analysis and SHAP explainability techniques were used to identify the most important features.

Different feature subsets were tested:

* Top 5 Features
* Top 6 Features
* Top 7 Features
* Top 8 Features
* Top 10 Features
* Top 15 Features
* Top 20 Features

The Top 8 feature model provided the best performance and was selected for deployment.

### 6. Model Evaluation

The model was evaluated using:

* MAE (Mean Absolute Error)
* RMSE (Root Mean Squared Error)
* R² Score

Best Model Results:

* MAE ≈ 18.89
* RMSE ≈ 27.20
* R² ≈ 0.744

---

## Explainable AI

SHAP (SHapley Additive Explanations) was used to understand feature importance and model behavior.

Important features identified include:

* cycle
* sensor_14_roll_mean
* sensor_14_ewm
* sensor_11_roll_mean
* sensor_13_roll_std
* sensor_15_roll_mean
* sensor_4_roll_mean
* sensor_13_roll_mean

These features contributed the most to RUL prediction.

---

## Deployment

A Streamlit dashboard was developed for user interaction.

Features of the dashboard:

* User enters engine sensor values
* Model predicts Remaining Useful Life (RUL)
* Risk level is displayed
* Maintenance recommendation is provided

Risk Categories:

* Low Risk → RUL > 100
* Medium Risk → 50 < RUL ≤ 100
* High Risk → RUL ≤ 50

---

## Technologies Used

Programming Language:

* Python

Libraries:

* Pandas
* NumPy
* Scikit-Learn
* LightGBM
* XGBoost
* CatBoost
* SHAP
* Matplotlib
* Seaborn
* Joblib
* Streamlit

Development Environment:

* Jupyter Notebook
* VS Code

---

## Project Outcome

This project successfully demonstrates how Machine Learning can be applied to Predictive Maintenance problems in aviation. The developed model can estimate Remaining Useful Life of aircraft engines with good accuracy and provide useful insights for maintenance planning.

---

## Author

Sanjay Duduka

Domain: Data Science and Machine Learning

Project: Turbofan Engine Remaining Useful Life (RUL) Prediction (NASA CMAPSS FD002 Dataset)

# License

This project was developed as part of the UPskill Internship program for learning and educational purposes.
