<div align="center">

# ✈️ Turbofan Engine Remaining Useful Life (RUL) Prediction
### Predictive Maintenance using Machine Learning on NASA C-MAPSS FD004 Dataset

Predict the **Remaining Useful Life (RUL)** of aircraft turbofan engines using advanced feature engineering, operating condition clustering, ensemble learning, and explainable AI.

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![CatBoost](https://img.shields.io/badge/CatBoost-FFCC00?style=for-the-badge&logo=cat&logoColor=black)
![XGBoost](https://img.shields.io/badge/XGBoost-EC1C24?style=for-the-badge)
![LightGBM](https://img.shields.io/badge/LightGBM-4CAF50?style=for-the-badge)
![SHAP](https://img.shields.io/badge/SHAP-FF6F00?style=for-the-badge)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

</div>

---

# 📖 Project Overview

Aircraft engine failures can lead to expensive maintenance costs, operational delays, and safety risks. Instead of relying on fixed maintenance schedules, predictive maintenance estimates the **Remaining Useful Life (RUL)** of each engine using historical sensor measurements.

This project develops a complete machine learning pipeline on the **NASA C-MAPSS FD004 Turbofan Engine Degradation Dataset**, combining feature engineering, operating condition clustering, ensemble regression models, hyperparameter optimization, and SHAP explainability to accurately predict engine degradation.

---

# 🎯 Objectives

- Predict Remaining Useful Life (RUL) of turbofan engines
- Reduce unexpected engine failures
- Support predictive maintenance planning
- Identify critical degradation sensors
- Build a deployment-ready machine learning model
- Improve model interpretability using Explainable AI (SHAP)

---

# 🛠 Tech Stack

<table>
<tr>
<td align="center">

<img src="https://raw.githubusercontent.com/devicons/devicon/master/icons/python/python-original.svg" width="55"/><br>
Python

</td>

<td align="center">

<img src="https://raw.githubusercontent.com/devicons/devicon/master/icons/pandas/pandas-original.svg" width="55"/><br>
Pandas

</td>

<td align="center">

<img src="https://raw.githubusercontent.com/devicons/devicon/master/icons/numpy/numpy-original.svg" width="55"/><br>
NumPy

</td>

<td align="center">

<img src="https://upload.wikimedia.org/wikipedia/commons/0/05/Scikit_learn_logo_small.svg" width="60"/><br>
Scikit-Learn

</td>

<td align="center">

<img src="https://catboost.ai/images/logo.png" width="60"/><br>
CatBoost

</td>
</tr>

<tr>

<td align="center">

<img src="https://xgboost.ai/images/logo/xgboost-logo.png" width="60"/><br>
XGBoost

</td>

<td align="center">

<img src="https://lightgbm.readthedocs.io/en/latest/_static/LightGBM_logo_black_text.svg" width="90"/><br>
LightGBM

</td>

<td align="center">

<img src="https://shap.readthedocs.io/en/latest/_images/shap_logo.png" width="70"/><br>
SHAP

</td>

<td align="center">

<img src="https://raw.githubusercontent.com/devicons/devicon/master/icons/matplotlib/matplotlib-original.svg" width="55"/><br>
Matplotlib

</td>

<td align="center">

<img src="https://raw.githubusercontent.com/devicons/devicon/master/icons/jupyter/jupyter-original.svg" width="55"/><br>
Jupyter

</td>

</tr>
</table>

---

# 📂 Dataset

**Dataset:** NASA C-MAPSS Turbofan Engine Degradation Dataset

**Subset Used:** FD004

### Dataset Characteristics

- Multiple engine operating conditions
- Multiple fault modes
- Time-series degradation data
- 21 sensor measurements
- 3 operational settings
- Complete engine run-to-failure trajectories

Target Variable:

```
Remaining Useful Life (RUL)
```

---

# 🔄 Machine Learning Pipeline

```text
NASA FD004 Dataset
        │
        ▼
Data Cleaning
        │
        ▼
RUL Calculation
        │
        ▼
RUL Capping (125 Cycles)
        │
        ▼
Low Variance Feature Removal
        │
        ▼
Operating Condition Clustering
        │
        ▼
Cluster-wise Feature Scaling
        │
        ▼
Feature Engineering
 • Rolling Mean
 • First Difference
 • Exponential Moving Average
        │
        ▼
Model Training
        │
        ▼
Hyperparameter Optimization
        │
        ▼
Best CatBoost Model
        │
        ▼
SHAP Explainability
        │
        ▼
Prediction & Model Export
```

---

# ⚙ Data Preprocessing

### ✔ Dataset Validation

- Missing Value Analysis
- Duplicate Record Detection
- Dataset Integrity Verification

---

### ✔ Remaining Useful Life Calculation

For every engine,

```
RUL = Maximum Cycle − Current Cycle
```

---

### ✔ RUL Capping

Maximum RUL values were capped at

```
125 Cycles
```

This prevents extremely large target values from dominating model learning.

---

### ✔ Low Variance Sensor Removal

The following sensors contained almost no useful information:

- sensor_10
- sensor_16

Removing them reduces noise and improves model efficiency.

---

# ⚡ Feature Engineering

Several temporal features were generated to better capture degradation trends.

### Rolling Mean

- Window Size = 5
- Smooths noisy sensor measurements

---

### First Order Difference

Captures sudden changes between consecutive engine cycles.

---

### Exponential Weighted Moving Average

- Span = 5

Assigns greater importance to recent engine behavior.

---

### Missing Value Handling

Rolling and difference operations introduced missing values.

These were handled using

```
Backward Fill (bfill)
```

---

# 🔥 Operating Condition Clustering

Since engines operate under multiple environmental conditions,

K-Means clustering was applied using operational settings.

Each cluster was then normalized independently using

```
StandardScaler
```

This significantly improves consistency across varying operating environments.

---

# 🤖 Machine Learning Models

The following regression models were evaluated.

| Model | Purpose |
|---------|----------|
| Random Forest | Ensemble Regression |
| Extra Trees | Randomized Tree Ensemble |
| XGBoost | Gradient Boosting |
| LightGBM | Histogram Gradient Boosting |
| CatBoost | Ordered Gradient Boosting |

---

# 🚀 Hyperparameter Optimization

The final CatBoost model was optimized using

- RandomizedSearchCV
- GroupKFold Cross Validation

### Tuned Parameters

- iterations
- depth
- learning_rate
- l2_leaf_reg
- subsample

---

# 📊 Final Model Performance

| Metric | Score |
|----------|-------:|
| MAE | **20.74** |
| RMSE | **28.24** |
| R² Score | **0.73** |

CatBoost achieved the best balance between prediction accuracy and generalization across unseen engines.

---

# ⭐ Top 10 Important Features

| Rank | Feature |
|------:|---------|
| 1 | cycle |
| 2 | sensor_11_ewm |
| 3 | sensor_11_roll_mean |
| 4 | sensor_14_roll_mean |
| 5 | sensor_6_roll_mean |
| 6 | sensor_6_ewm |
| 7 | sensor_4_roll_mean |
| 8 | sensor_4_ewm |
| 9 | sensor_14_ewm |
| 10 | sensor_8_roll_mean |

---

# 🔍 Explainable AI

Model predictions were interpreted using **SHAP (SHapley Additive Explanations)**.

Generated visualizations include:

- SHAP Summary Plot
- Feature Importance Plot
- Waterfall Plot

These explain how each sensor contributes to the predicted Remaining Useful Life for individual engines.

---

# 📁 Project Structure

```
Turbofan-RUL-Prediction/
│
├── data/
│   ├── train_FD004.txt
│   ├── test_FD004.txt
│   └── RUL_FD004.txt
│
├── notebooks/
│   └── Turbofan_RUL_Prediction.ipynb
│
├── models/
│   ├── FD004_rul_model.pkl
│   └── FD004_feature_columns.pkl
│
├── outputs/
│   └── FD004_predictions.csv
│
├── README.md
└── requirements.txt
```

---

# 💾 Model Outputs

The trained pipeline exports:

```
FD004_predictions.csv
```

```
FD004_rul_model.pkl
```

```
FD004_feature_columns.pkl
```

These files are ready for deployment or integration into predictive maintenance applications.

---

# 🚀 Installation

```bash
git clone https://github.com/yourusername/Turbofan-RUL-Prediction.git

cd Turbofan-RUL-Prediction

pip install -r requirements.txt
```

---

# ▶ Run

```bash
jupyter notebook
```

Open

```
Turbofan_RUL_Prediction.ipynb
```

Run all cells sequentially.

---

# 📌 Key Highlights

- End-to-end predictive maintenance pipeline
- NASA FD004 dataset implementation
- Operating condition clustering using K-Means
- Temporal feature engineering
- Comparison of five ensemble regression models
- CatBoost hyperparameter optimization
- SHAP-based model interpretability
- Top-10 feature selection experiment
- Deployment-ready serialized model

---

# 🎯 Future Improvements

- Deep Learning models (LSTM, GRU, Transformer)
- Real-time streaming predictions
- FastAPI deployment
- Interactive dashboard using Streamlit
- Remaining life monitoring dashboard
- MLOps pipeline with Docker and CI/CD

---

# 📚 References

- NASA C-MAPSS Turbofan Engine Degradation Dataset
- CatBoost Documentation
- Scikit-Learn Documentation
- SHAP Documentation
- XGBoost Documentation
- LightGBM Documentation

---

# 👨‍💻 Author

**Sanjay Duduka**

Computer Science Undergraduate

Machine Learning • Data Science • Predictive Analytics • Python

⭐ If you found this project useful, consider giving it a **Star** on GitHub.