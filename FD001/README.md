# Turbofan Engine Remaining Useful Life (RUL) Prediction (FD001)

This project is based on Predictive Maintenance (PdM) of turbofan aircraft engines using Machine Learning techniques on the NASA CMAPSS dataset.

The main objective of this project is to predict the Remaining Useful Life (RUL) of an aircraft engine before failure by analyzing sensor readings and engine degradation patterns.

Through this project, I learned how Machine Learning can be applied in real-world industrial maintenance systems to predict engine health and support maintenance planning.

---

# Project Overview

In this project, I developed a complete Machine Learning pipeline for predicting the Remaining Useful Life (RUL) of turbofan engines using sensor data collected from aircraft engines.

The project includes:

* Data preprocessing
* RUL generation
* Exploratory Data Analysis (EDA)
* Feature engineering
* Model training and comparison
* Hyperparameter tuning
* SHAP Explainability
* Feature selection
* Model retraining
* Streamlit dashboard deployment

---

# Dataset Information

Dataset Used:

* NASA CMAPSS Turbofan Engine Degradation Dataset
* FD001 Subset

Dataset Details:

| Feature              | Value |
| -------------------- | ----- |
| Operating Conditions | 1     |
| Fault Modes          | 1     |
| Engines              | 100   |
| Sensors              | 21    |

Files Used:

* train_FD001.txt
* test_FD001.txt
* RUL_FD001.txt

---

# Technologies Used

Programming Language:

* Python

Libraries:

* Pandas
* NumPy
* Scikit-learn
* XGBoost
* CatBoost
* LightGBM
* SHAP
* Matplotlib
* Plotly
* Streamlit
* Joblib

---

# Machine Learning Workflow

## 1. Data Preprocessing

In this step, I performed:

* Loading the dataset
* Assigning column names
* Checking missing values
* Statistical analysis
* Removing low variance features

The following sensors were removed because they were not contributing significantly to model performance:

* sensor_1
* sensor_5
* sensor_6
* sensor_10
* sensor_16
* sensor_18
* sensor_19

---

## 2. Remaining Useful Life (RUL) Generation

RUL values were generated using:

```python
RUL = max_cycle - current_cycle
```

Where:

* max_cycle = maximum cycle of an engine
* current_cycle = current operating cycle

This target variable represents how many cycles remain before engine failure.

---

## 3. Exploratory Data Analysis (EDA)

I performed several exploratory analysis tasks such as:

* Sensor trend analysis
* Correlation analysis
* Degradation pattern visualization
* Engine-wise sensor behavior analysis

From the analysis, some important degradation sensors were identified:

* sensor_4
* sensor_11
* sensor_15
* sensor_3
* sensor_9

---

## 4. Feature Engineering

To improve model performance, additional features were created from important sensors.

Created Features:

* Rolling Mean Features
* Exponentially Weighted Moving Average (EWM) Features

Examples:

* sensor_4_roll_mean
* sensor_4_ewm
* sensor_11_roll_mean
* sensor_11_ewm
* sensor_15_roll_mean
* sensor_15_ewm
* sensor_3_ewm
* sensor_2_roll_mean
* sensor_9_ewm

These features helped the model capture both long-term degradation trends and recent changes in sensor behavior.

---

# Machine Learning Models Used

The following regression models were trained and compared:

| Model                       | Purpose                |
| --------------------------- | ---------------------- |
| Random Forest Regressor     | Ensemble Learning      |
| Gradient Boosting Regressor | Boosting Technique     |
| Extra Trees Regressor       | Randomized Ensemble    |
| XGBoost Regressor           | Advanced Boosting      |
| LightGBM Regressor          | Fast Gradient Boosting |
| CatBoost Regressor          | Gradient Boosting      |

The best-performing model was selected based on evaluation metrics.

---

# Hyperparameter Tuning

To improve model performance, I used RandomizedSearchCV for hyperparameter tuning.

Parameters Tuned:

* n_estimators
* learning_rate
* max_depth
* subsample
* min_samples_split
* min_samples_leaf

Best Model:

* Gradient Boosting Regressor

---

# Explainable AI using SHAP

SHAP (SHapley Additive Explanations) was used to understand how different features contributed to model predictions.

Generated SHAP Visualizations:

* SHAP Summary Plot
* SHAP Bar Plot
* SHAP Force Plot
* SHAP Waterfall Plot

This helped in identifying the most important features affecting RUL prediction.

---

# Feature Selection and Model Retraining

After training the model with all features, I performed feature importance analysis and selected the most relevant features.

Reasons for Feature Selection:

* Reduce feature redundancy
* Improve interpretability
* Simplify deployment
* Reduce model complexity

Selected Features:

* cycle
* sensor_4_roll_mean
* sensor_4_ewm
* sensor_11_roll_mean
* sensor_11_ewm
* sensor_15_roll_mean
* sensor_15_ewm
* sensor_3_ewm
* sensor_2_roll_mean
* sensor_9_ewm

The model was retrained using only these important features.

---

# Model Performance

## Full Feature Model

| Metric   | Score |
| -------- | ----- |
| MAE      | 13.07 |
| RMSE     | 18.19 |
| R² Score | 0.808 |

## Compact Retrained Model

| Metric   | Score |
| -------- | ----- |
| MAE      | 13.46 |
| RMSE     | 18.48 |
| R² Score | 0.802 |

Although there was a small decrease in performance, the compact model became easier to understand, maintain, and deploy.

---

# Streamlit Dashboard

A Streamlit dashboard was developed for real-time prediction of Remaining Useful Life (RUL).

Dashboard Features:

* Manual sensor input
* Real-time RUL prediction
* Engine health monitoring
* Failure risk estimation
* Important sensor visualization
* Prediction interpretation

---

# Project Structure

```bash
FD001/
│
├── app.py
├── FD001.ipynb
├── processed_FD001.csv
├── final_compact_rul_model_FD001.pkl
├── top_selected_features_FD001.pkl
├── feature_display_names_FD001.pkl
├── requirements.txt
├── README.md
```

---

# How to Run the Project

### Clone Repository

```bash
git clone <repository-link>
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run Streamlit Dashboard

```bash
cd FD001
streamlit run app.py
```

---

# Saved Model Files

| File Name                         | Purpose                 |
| --------------------------------- | ----------------------- |
| final_compact_rul_model_FD001.pkl | Final trained model     |
| top_selected_features_FD001.pkl   | Important features      |
| feature_display_names_FD001.pkl   | Dashboard display names |

---

# Key Learnings

Through this project, I gained practical experience in:

* Predictive Maintenance
* Remaining Useful Life Prediction
* Time-Series Feature Engineering
* Regression Modeling
* Hyperparameter Tuning
* Explainable AI using SHAP
* Feature Selection
* Model Retraining
* Streamlit Dashboard Development

---

# Author

Sanjay Duduka

Data Science and Machine Learning

Project: Turbofan Engine Remaining Useful Life (RUL) Prediction (NASA CMAPSS FD001 Dataset)

---

# License

This project was developed as part of the UPskill Internship program for learning and educational purposes.
