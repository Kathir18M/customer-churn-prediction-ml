"""Model loading, input validation, feature engineering, and churn prediction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

DEFAULT_MODEL_PATH = Path("artifacts/customer_churn_model.pkl")

RAW_REQUIRED_COLUMNS: list[str] = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
]

CATEGORICAL_OPTIONS: dict[str, list[Any]] = {
    "gender": ["Female", "Male"],
    "SeniorCitizen": [0, 1],
    "Partner": ["Yes", "No"],
    "Dependents": ["Yes", "No"],
    "PhoneService": ["Yes", "No"],
    "MultipleLines": ["No phone service", "No", "Yes"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["No", "Yes", "No internet service"],
    "OnlineBackup": ["No", "Yes", "No internet service"],
    "DeviceProtection": ["No", "Yes", "No internet service"],
    "TechSupport": ["No", "Yes", "No internet service"],
    "StreamingTV": ["No", "Yes", "No internet service"],
    "StreamingMovies": ["No", "Yes", "No internet service"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["Yes", "No"],
    "PaymentMethod": [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ],
}

CONTRACT_RISK_MAP: dict[str, int] = {
    "Month-to-month": 2,
    "One year": 1,
    "Two year": 0,
}

TENURE_BINS = [-1, 12, 24, 48, 72]
TENURE_LABELS = ["0-12 Months", "13-24 Months", "25-48 Months", "49-72 Months"]


def load_model_artifact(model_path: str | Path = DEFAULT_MODEL_PATH) -> dict[str, Any]:
    """Load the serialized churn model artifact and validate its required keys."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Model artifact not found at '{path}'.")

    try:
        artifact = joblib.load(path)
    except Exception as exc:
        raise RuntimeError(f"Failed to load model artifact from '{path}': {exc}") from exc

    required_keys = {"model", "model_name", "threshold", "feature_columns", "metrics"}
    if not isinstance(artifact, dict) or not required_keys.issubset(artifact.keys()):
        missing = required_keys - (set(artifact.keys()) if isinstance(artifact, dict) else set())
        raise ValueError(f"Model artifact is missing expected keys: {sorted(missing)}")

    return artifact


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute engineered features using the exact definitions from the training notebook."""
    engineered = df.copy()

    engineered["TotalServices"] = (
        (engineered["PhoneService"] == "Yes").astype(int)
        + (engineered["InternetService"] != "No").astype(int)
        + (engineered["OnlineSecurity"] == "Yes").astype(int)
        + (engineered["OnlineBackup"] == "Yes").astype(int)
        + (engineered["DeviceProtection"] == "Yes").astype(int)
        + (engineered["TechSupport"] == "Yes").astype(int)
        + (engineered["StreamingTV"] == "Yes").astype(int)
        + (engineered["StreamingMovies"] == "Yes").astype(int)
    )

    engineered["AverageMonthlyCharge"] = (
        engineered["TotalCharges"] / engineered["tenure"].replace(0, np.nan)
    )

    engineered["TenureGroup"] = pd.cut(
        engineered["tenure"],
        bins=TENURE_BINS,
        labels=TENURE_LABELS,
    )

    engineered["ContractRisk"] = engineered["Contract"].map(CONTRACT_RISK_MAP)

    return engineered


def validate_and_clean_raw_inputs(df: pd.DataFrame) -> pd.DataFrame:
    """Validate required raw columns, coerce numeric fields, and check for invalid values."""
    if df is None or df.empty:
        raise ValueError("Input dataset is empty. Please provide at least one customer record.")

    missing_cols = [col for col in RAW_REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {', '.join(missing_cols)}")

    cleaned = df.copy()

    # Coerce numeric columns; reject non-empty non-numeric strings
    numeric_cols = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
    for col in numeric_cols:
        raw_series = cleaned[col]
        coerced = pd.to_numeric(raw_series, errors="coerce")
        non_empty_bad = raw_series.notna() & (raw_series.astype(str).str.strip() != "") & coerced.isna()
        if non_empty_bad.any():
            raise ValueError(f"Column '{col}' contains non-numeric values.")
        cleaned[col] = coerced

    # SeniorCitizen, tenure, MonthlyCharges are required; TotalCharges may be NaN (imputed by pipeline)
    strict_numeric_cols = ["SeniorCitizen", "tenure", "MonthlyCharges"]
    required_non_null_cols = [c for c in RAW_REQUIRED_COLUMNS if c != "TotalCharges"]
    null_counts = cleaned[required_non_null_cols].isnull().sum()
    cols_with_nulls = null_counts[null_counts > 0]
    if not cols_with_nulls.empty:
        details = ", ".join(f"{col} ({cnt})" for col, cnt in cols_with_nulls.items())
        raise ValueError(f"Missing values found in: {details}")

    # Range checks for numeric columns
    if (cleaned["tenure"] < 0).any() or (cleaned["tenure"] > 72).any():
        raise ValueError("Column 'tenure' must be between 0 and 72 months.")
    if (cleaned["MonthlyCharges"] < 0).any():
        raise ValueError("Column 'MonthlyCharges' must be non-negative.")
    if (cleaned["TotalCharges"].dropna() < 0).any():
        raise ValueError("Column 'TotalCharges' must be non-negative.")
    if not cleaned["SeniorCitizen"].isin([0, 1]).all():
        raise ValueError("Column 'SeniorCitizen' must be 0 or 1.")

    # Validate categorical values
    for col, allowed in CATEGORICAL_OPTIONS.items():
        if col == "SeniorCitizen":
            continue
        cleaned[col] = cleaned[col].astype(str).str.strip()
        invalid_vals = set(cleaned[col].unique()) - set(allowed)
        if invalid_vals:
            raise ValueError(
                f"Invalid values in '{col}': {sorted(invalid_vals)}. "
                f"Expected one of: {allowed}"
            )

    return cleaned


def prepare_features(df: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    """Validate raw inputs, compute engineered features, and align exact feature column order."""
    cleaned = validate_and_clean_raw_inputs(df)
    featured = engineer_features(cleaned)

    missing_model_cols = [col for col in feature_columns if col not in featured.columns]
    if missing_model_cols:
        raise ValueError(f"Missing engineered model columns: {missing_model_cols}")

    return featured[feature_columns].copy()


def assign_risk_level(probabilities: np.ndarray | pd.Series) -> pd.Series:
    """Assign Low Risk, Medium Risk, or High Risk using the notebook thresholds."""
    return pd.cut(
        pd.Series(probabilities, dtype=float),
        bins=[-0.001, 0.30, 0.60, 1.001],
        labels=["Low Risk", "Medium Risk", "High Risk"],
    ).astype(str)


def predict_single(customer_data: dict[str, Any], artifact: dict[str, Any]) -> dict[str, Any]:
    """Predict churn probability, binary label, and risk level for a single customer."""
    df_single = pd.DataFrame([customer_data])
    X_input = prepare_features(df_single, artifact["feature_columns"])

    model = artifact["model"]
    threshold = float(artifact["threshold"])

    prob = float(model.predict_proba(X_input)[:, 1][0])
    predicted_churn = int(prob >= threshold)
    risk_level = str(assign_risk_level(np.array([prob])).iloc[0])

    return {
        "churn_probability": prob,
        "predicted_churn": predicted_churn,
        "predicted_label": "Churn" if predicted_churn == 1 else "Retain",
        "risk_level": risk_level,
        "threshold": threshold,
        "model_name": artifact["model_name"],
        "prepared_features": X_input,
    }


def predict_batch(df: pd.DataFrame, artifact: dict[str, Any]) -> pd.DataFrame:
    """Run batch churn prediction while preserving customerID (if present) and excluding target."""
    # Exclude Churn target if present in uploaded CSV
    working_df = df.copy()
    X_input = prepare_features(working_df, artifact["feature_columns"])

    model = artifact["model"]
    threshold = float(artifact["threshold"])

    probabilities = model.predict_proba(X_input)[:, 1]
    predicted_churn = (probabilities >= threshold).astype(int)
    risk_levels = assign_risk_level(probabilities)

    results = working_df.drop(columns=["Churn"], errors="ignore").copy()
    results["Churn Probability"] = np.round(probabilities, 4)
    results["Predicted Churn"] = np.where(predicted_churn == 1, "Yes", "No")
    results["Risk Level"] = risk_levels.values

    return results


def get_example_batch_template() -> pd.DataFrame:
    """Return a clean 3-row example CSV template matching the expected batch input schema."""
    return pd.DataFrame(
        [
            {
                "customerID": "7590-VHVEG",
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 1,
                "PhoneService": "No",
                "MultipleLines": "No phone service",
                "InternetService": "DSL",
                "OnlineSecurity": "No",
                "OnlineBackup": "Yes",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 29.85,
                "TotalCharges": 29.85,
            },
            {
                "customerID": "5575-GNVDE",
                "gender": "Male",
                "SeniorCitizen": 0,
                "Partner": "No",
                "Dependents": "No",
                "tenure": 34,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "DSL",
                "OnlineSecurity": "Yes",
                "OnlineBackup": "No",
                "DeviceProtection": "Yes",
                "TechSupport": "No",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "One year",
                "PaperlessBilling": "No",
                "PaymentMethod": "Mailed check",
                "MonthlyCharges": 56.95,
                "TotalCharges": 1889.50,
            },
            {
                "customerID": "3668-QPYBK",
                "gender": "Male",
                "SeniorCitizen": 0,
                "Partner": "No",
                "Dependents": "No",
                "tenure": 2,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "DSL",
                "OnlineSecurity": "Yes",
                "OnlineBackup": "Yes",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Mailed check",
                "MonthlyCharges": 53.85,
                "TotalCharges": 108.15,
            },
        ]
    )
