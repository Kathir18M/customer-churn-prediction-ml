# Customer Churn Prediction & Retention Analytics Using Machine Learning

## Overview
An end-to-end machine learning and business intelligence web application built with **Streamlit** and **Scikit-learn** to analyze telecommunications customer churn, score individual and batch churn risk, and surface data-backed retention strategies.

## Business Problem
Customer acquisition in telecommunications is significantly more expensive than customer retention. Identifying which customers are likely to churn—and understanding the contract, service, tenure, and billing factors associated with attrition—enables retention teams to prioritize proactive outreach before accounts are lost.

## Project Objectives
- Understand customer churn patterns across contracts, services, tenure, and payment methods.
- Identify customers with a high probability of leaving using a trained classification pipeline and tuned decision threshold.
- Provide real-time single-customer churn scoring and batch CSV prediction workflows.
- Surface interpretable feature importance and segment-level churn exposure.
- Translate data findings into practical, actionable retention strategies.

## Dataset Information
- **Dataset:** IBM Telco Customer Churn Sample Dataset
- **Source:** [Kaggle — Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- **Scale:** 7,043 customer records, 21 raw columns (1,869 churned / 26.54%; 5,174 retained / 73.46%).

## Technologies Used
- **Language:** Python 3.12
- **Web Framework:** Streamlit
- **Data & Numerics:** Pandas, NumPy
- **Machine Learning:** Scikit-learn (`1.6.1`), Joblib
- **Visualization:** Plotly, Matplotlib, Seaborn
- **Experimentation:** Google Colab

## Project Architecture
```text
Customer_Churn_Prediction/
├── app.py                              # Main Streamlit multi-page application
├── requirements.txt                    # Python dependencies
├── README.md                           # Project documentation
├── .gitignore                          # Git exclusion rules
├── artifacts/
│   └── customer_churn_model.pkl        # Saved pipeline, threshold, feature schema & test metrics
├── notebooks/
│   └── Customer_Churn_Prediction.ipynb # End-to-end EDA, training & evaluation notebook
├── outputs/
│   ├── customer_data_cleaned.csv       # Cleaned dataset with engineered features (7,043 rows)
│   ├── churn_predictions.csv           # Held-out test set predictions (1,409 rows)
│   ├── feature_importance.csv          # Permutation importance scores (23 features)
│   └── model_comparison.csv            # Validation comparison (Logistic Regression vs Random Forest)
├── src/
│   ├── __init__.py
│   ├── prediction.py                   # Artifact loading, validation, feature engineering & scoring
│   └── analytics.py                    # KPI calculations, segmentation filters & business insights
└── tests/
    └── test_app.py                     # Automated unit tests for prediction and analytics
```

## Data Cleaning & EDA Methodology
1. Converted `TotalCharges` to numeric (`pd.to_numeric(..., errors="coerce")`), identifying 11 blank/missing values handled during pipeline imputation.
2. Removed duplicate checks and mapped `Churn` (`Yes` -> `1`, `No` -> `0`).
3. Explored churn distributions across `Contract`, `tenure`, `MonthlyCharges`, `PaymentMethod`, `InternetService`, and numeric correlations.

## Feature Engineering
Four domain features are computed identically in training and inference:
- `TotalServices`: Count of active subscribed services (`PhoneService`, `InternetService != "No"`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`).
- `AverageMonthlyCharge`: `TotalCharges / tenure` (with `tenure == 0` handled as `NaN` and median-imputed by the pipeline).
- `TenureGroup`: Binned tenure (`0-12 Months`, `13-24 Months`, `25-48 Months`, `49-72 Months`).
- `ContractRisk`: Ordinal risk encoding (`Month-to-month`: `2`, `One year`: `1`, `Two year`: `0`).

## Model Training Methodology
- Stratified 60% / 20% / 20% train / validation / test split (`random_state=42`).
- Preprocessing via `ColumnTransformer`: median imputation + `StandardScaler` for 7 numeric features; most-frequent imputation + `OneHotEncoder(handle_unknown="ignore")` for 16 categorical features.
- Compared **Logistic Regression** (`class_weight="balanced"`, `max_iter=2000`) and **Random Forest** (`n_estimators=300`, `max_depth=12`, `min_samples_split=5`, `class_weight="balanced"`).
- Selected the model with the highest validation **PR-AUC** (`Logistic Regression`) and tuned the probability decision threshold on the validation set to maximize F1 (`0.6107`).

## Model Evaluation Metrics

### Validation Comparison (`outputs/model_comparison.csv`)
| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.7452 | 0.5131 | 0.7861 | 0.6209 | 0.8374 | 0.6480 |
| Random Forest | 0.7885 | 0.5918 | 0.6551 | 0.6218 | 0.8338 | 0.6336 |

### Final Held-Out Test Evaluation (`Logistic Regression`, Threshold = `0.6107`)
- **Accuracy:** `0.7800`
- **Precision:** `0.5687`
- **Recall:** `0.7086`
- **F1 Score:** `0.6310`
- **ROC-AUC:** `0.8436`
- **PR-AUC:** `0.6414`

## Dashboard Features
1. **Executive Overview:** KPI cards and interactive Plotly distributions across churn, contract, internet service, payment method, and tenure.
2. **Customer Analytics:** Multi-dimensional filtering (Contract, Internet Service, Payment Method, Tenure Group, Churn Status, Monthly Charges) with responsive charts.
3. **Single Customer Prediction:** Validated input form with probability gauge, threshold classification, and risk tiering (`Low Risk`, `Medium Risk`, `High Risk`).
4. **Batch Customer Prediction:** Downloadable CSV template, schema/value validation, batch scoring, risk distribution chart, and downloadable scored CSV.
5. **Model Performance:** Saved test metrics, confusion matrix, precision-recall curve, and model comparison.
6. **Feature Importance:** Top 10 / Top 15 permutation importance charts and full ranking table.
7. **Business Insights & Strategy:** Data-backed churn drivers, high-exposure segments, and recommended retention actions.
8. **About Project:** Architecture, stack, and 12-step workflow summary.

## Installation & Local Execution
```bash
# 1. Create and activate virtual environment
python -m venv venv
# Windows PowerShell:
.\venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run automated tests
python -m unittest discover -s tests -v

# 4. Launch the Streamlit application
streamlit run app.py
```

## Screenshots
Screenshots of the running dashboard can be saved in `screenshots/`.

## Limitations
- Predictions are based on historical IBM Telco sample patterns and should be treated as probabilistic estimates rather than guarantees.
- Permutation feature importance reflects predictive usefulness to the model and does not establish causal relationships.
- The model artifact was serialized with `scikit-learn==1.6.1`; running with incompatible `scikit-learn` versions is not supported.

## Future Improvements
- Incorporate time-series usage/billing trend features and customer support interaction logs.
- Add automated model monitoring and periodic recalibration pipelines.
- Integrate SHAP explanations for per-customer local feature attributions.

## Author
Built as a production-style Customer Churn Prediction & Retention Analytics application.
