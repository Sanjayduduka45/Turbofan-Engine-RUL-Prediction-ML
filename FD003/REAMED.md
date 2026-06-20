
# Turbofan Engine Remaining Useful Life (RUL) Prediction (FD003)

This project is developed using the NASA CMAPSS Turbofan Engine Dataset for predicting the Remaining Useful Life (RUL) of aircraft engines.

The main objective of this project is to estimate how many operational cycles are left before an engine reaches failure condition. Predicting RUL helps in performing maintenance activities before engine failure occurs and reduces unexpected breakdowns.

This project was completed as part of my Machine Learning and Data Science learning journey under the UPskill Internship Program.

---

# Project Overview

In this project, I built a complete Machine Learning pipeline for aircraft engine health monitoring and Remaining Useful Life prediction.

The project includes:

* Data preprocessing
* RUL generation
* Exploratory Data Analysis (EDA)
* Feature engineering
* Training multiple regression models
* Hyperparameter tuning
* SHAP Explainability
* Feature selection
* Model retraining
* Streamlit dashboard development

---

# Dataset Information

Dataset Used:

* NASA CMAPSS Turbofan Engine Degradation Dataset
* FD003 Subset

Dataset Files:

* train_FD003.txt
* test_FD003.txt
* RUL_FD003.txt

Dataset Details:

| Feature              | Value |
| -------------------- | ----- |
| Operating Conditions | 1     |
| Fault Modes          | 2     |
| Engines              | 100   |
| Sensors              | 21    |

---

# Technologies Used

Programming Language:

* Python

Libraries:

* Pandas
* NumPy
* Scikit-learn
* SHAP
* Matplotlib
* Seaborn
* Joblib
* Streamlit

---

# Data Preprocessing

The following preprocessing steps were performed:

* Added proper column names
* Checked missing values
* Performed statistical analysis
* Removed unnecessary features
* Generated Remaining Useful Life labels

RUL was calculated using:

```python
RUL = max_cycle - current_cycle
```

where:

* max_cycle = maximum operating cycle of engine
* current_cycle = current engine cycle

---

# Exploratory Data Analysis (EDA)

EDA was performed to understand engine degradation behavior.

Activities performed:

* Sensor trend analysis
* Correlation analysis
* Sensor degradation visualization
* Engine-wise behavior analysis

This helped in identifying important sensors responsible for engine degradation.

---

# Feature Engineering

To improve model performance, additional features were created from important sensors.

Feature engineering techniques used:

* Rolling Mean
* Rolling Standard Deviation
* Exponential Weighted Moving Average (EWM)

Examples:

* sensor_11_roll_mean
* sensor_14_roll_mean
* sensor_4_roll_mean
* sensor_17_ewm
* sensor_11_ewm

These engineered features helped the model capture degradation patterns more effectively.

---

# Machine Learning Models Used

Different regression models were trained and compared.

Models:

* Random Forest Regressor
* Extra Trees Regressor
* Gradient Boosting Regressor
* XGBoost Regressor
* LightGBM Regressor
* CatBoost Regressor

After evaluation, the best model was selected.

---

# Hyperparameter Tuning

RandomizedSearchCV was used to optimize model performance.

Best Model:

* Gradient Boosting Regressor

Best Parameters:

```python
{
    'subsample': 0.7,
    'n_estimators': 300,
    'min_samples_split': 10,
    'min_samples_leaf': 1,
    'max_features': 'sqrt',
    'max_depth': 3,
    'learning_rate': 0.05
}
```

---

# Explainable AI Using SHAP

SHAP was used to understand feature contributions and model predictions.

Generated Visualizations:

* SHAP Summary Plot
* SHAP Feature Importance Plot
* SHAP Waterfall Plot

Important Features Identified:

* cycle
* sensor_11_roll_mean
* sensor_14_roll_mean
* sensor_4_roll_mean
* sensor_11
* sensor_6
* sensor_17_ewm
* sensor_9
* sensor_3_roll_mean
* sensor_11_ewm

---

# Feature Selection and Retraining

After SHAP analysis, only the top important features were selected.

Selected Features:

```text
cycle
sensor_11_roll_mean
sensor_14_roll_mean
sensor_4_roll_mean
sensor_11
sensor_6
sensor_17_ewm
sensor_9
sensor_3_roll_mean
sensor_11_ewm
```

The model was retrained using these selected features to create a compact model suitable for deployment and dashboard usage.

Benefits:

* Reduced complexity
* Easier deployment
* Faster predictions
* Better interpretability

---

# Final Model Performance

Compact Retrained Model Performance:

| Metric   | Score |
| -------- | ----- |
| MAE      | 13.11 |
| RMSE     | 17.35 |
| R² Score | 0.824 |

The compact model achieved strong prediction performance while using only 10 important features.

---

# Streamlit Dashboard

A Streamlit dashboard was developed for real-time Remaining Useful Life prediction.

Dashboard Features:

* Manual sensor value input
* Real-time RUL prediction
* Engine health monitoring
* Risk level classification
* User-friendly interface

Risk Categories:

* Low Risk
* Medium Risk
* High Risk

---

# Project Structure

```text
FD003/
│
├── FD003.ipynb
├── app.py
├── processed_FD003.csv
├── fd003_dashboard_model.pkl
├── fd003_dashboard_features.pkl
├── fd003_predictions.csv
├── README.md
├── requirements.txt
```

---

# How to Run the Project

Install Required Libraries:

```bash
pip install -r requirements.txt
```

Run Dashboard:

```bash
streamlit run app.py
```

---

# Key Learnings

Through this project, I learned:

* Predictive Maintenance concepts
* Remaining Useful Life prediction
* Feature engineering techniques
* Ensemble machine learning models
* Hyperparameter tuning
* Explainable AI using SHAP
* Feature selection methods
* Model deployment using Streamlit

---

# Author

Sanjay Duduka

Data Science and Machine Learning Intern

Project: Turbofan Engine Remaining Useful Life (RUL) Prediction (NASA CMAPSS FD003 Dataset)

---

# Internship

This project was completed as part of the UPskill Internship Program for learning and educational purposes.
