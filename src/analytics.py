"""Data loading, KPI calculations, filtering, and business analytics helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

CLEANED_DATA_PATH = Path("outputs/customer_data_cleaned.csv")
MODEL_COMPARISON_PATH = Path("outputs/model_comparison.csv")
FEATURE_IMPORTANCE_PATH = Path("outputs/feature_importance.csv")
CHURN_PREDICTIONS_PATH = Path("outputs/churn_predictions.csv")


def load_csv_safe(path: str | Path) -> pd.DataFrame:
    """Load a CSV file with clear error reporting for missing or empty files."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Required data file not found: '{file_path}'.")
    df = pd.read_csv(file_path)
    if df.empty:
        raise ValueError(f"Data file '{file_path}' is empty.")
    return df


def load_customer_data(path: str | Path = CLEANED_DATA_PATH) -> pd.DataFrame:
    """Load the cleaned customer dataset and add readable churn labels."""
    df = load_csv_safe(path)
    if "Churn" in df.columns:
        df["ChurnLabel"] = df["Churn"].map({1: "Churned", 0: "Retained"})
    return df


def calculate_kpis(df: pd.DataFrame) -> dict[str, float | int]:
    """Calculate executive KPIs from the customer dataset."""
    if df.empty:
        return {
            "total_customers": 0,
            "churned_customers": 0,
            "retained_customers": 0,
            "churn_rate": 0.0,
            "avg_monthly_charges": 0.0,
            "avg_tenure": 0.0,
        }

    total_customers = int(len(df))
    churned_customers = int(df["Churn"].sum())
    retained_customers = int(total_customers - churned_customers)
    churn_rate = float((churned_customers / total_customers) * 100.0)
    avg_monthly_charges = float(df["MonthlyCharges"].mean())
    avg_tenure = float(df["tenure"].mean())

    return {
        "total_customers": total_customers,
        "churned_customers": churned_customers,
        "retained_customers": retained_customers,
        "churn_rate": churn_rate,
        "avg_monthly_charges": avg_monthly_charges,
        "avg_tenure": avg_tenure,
    }


def calculate_churn_summary(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Compute customer counts and churn rate (%) grouped by a categorical column."""
    if df.empty or group_col not in df.columns:
        return pd.DataFrame(columns=[group_col, "Total", "Churned", "Retained", "ChurnRate"])

    grouped = (
        df.groupby(group_col, observed=False)["Churn"]
        .agg(Total="count", Churned="sum")
        .reset_index()
    )
    grouped["Retained"] = grouped["Total"] - grouped["Churned"]
    grouped["ChurnRate"] = (grouped["Churned"] / grouped["Total"] * 100.0).round(2)
    return grouped


def filter_customer_data(
    df: pd.DataFrame,
    contracts: list[str] | None = None,
    internet_services: list[str] | None = None,
    payment_methods: list[str] | None = None,
    tenure_groups: list[str] | None = None,
    churn_statuses: list[str] | None = None,
    monthly_charge_range: tuple[float, float] | None = None,
) -> pd.DataFrame:
    """Apply interactive sidebar/page filters to the customer dataset."""
    filtered = df.copy()

    if contracts:
        filtered = filtered[filtered["Contract"].isin(contracts)]
    if internet_services:
        filtered = filtered[filtered["InternetService"].isin(internet_services)]
    if payment_methods:
        filtered = filtered[filtered["PaymentMethod"].isin(payment_methods)]
    if tenure_groups and "TenureGroup" in filtered.columns:
        filtered = filtered[filtered["TenureGroup"].isin(tenure_groups)]
    if churn_statuses and "ChurnLabel" in filtered.columns:
        filtered = filtered[filtered["ChurnLabel"].isin(churn_statuses)]
    if monthly_charge_range is not None:
        low, high = monthly_charge_range
        filtered = filtered[
            (filtered["MonthlyCharges"] >= low) & (filtered["MonthlyCharges"] <= high)
        ]

    return filtered


def compute_service_adoption(df: pd.DataFrame) -> pd.DataFrame:
    """Compute adoption counts and churn rates across optional add-on services."""
    service_cols = [
        "PhoneService",
        "MultipleLines",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
    ]
    rows: list[dict[str, Any]] = []
    for col in service_cols:
        if col not in df.columns:
            continue
        subscribed = df[df[col] == "Yes"]
        not_subscribed = df[df[col] != "Yes"]
        rows.append(
            {
                "Service": col,
                "Subscribed Count": int(len(subscribed)),
                "Adoption Rate (%)": round(len(subscribed) / len(df) * 100.0, 2) if len(df) else 0.0,
                "Churn Rate (Subscribed %)": (
                    round(subscribed["Churn"].mean() * 100.0, 2) if len(subscribed) else 0.0
                ),
                "Churn Rate (Not Subscribed %)": (
                    round(not_subscribed["Churn"].mean() * 100.0, 2) if len(not_subscribed) else 0.0
                ),
            }
        )
    return pd.DataFrame(rows)


def generate_business_insights(df: pd.DataFrame) -> dict[str, Any]:
    """Compute data-backed churn drivers and high-exposure segment statistics."""
    contract_rates = calculate_churn_summary(df, "Contract").set_index("Contract")["ChurnRate"].to_dict()
    tenure_rates = (
        calculate_churn_summary(df, "TenureGroup").set_index("TenureGroup")["ChurnRate"].to_dict()
    )
    payment_rates = (
        calculate_churn_summary(df, "PaymentMethod").set_index("PaymentMethod")["ChurnRate"].to_dict()
    )
    tech_support_rates = (
        calculate_churn_summary(df, "TechSupport").set_index("TechSupport")["ChurnRate"].to_dict()
    )
    internet_rates = (
        calculate_churn_summary(df, "InternetService").set_index("InternetService")["ChurnRate"].to_dict()
    )

    avg_monthly_churned = float(df.loc[df["Churn"] == 1, "MonthlyCharges"].mean())
    avg_monthly_retained = float(df.loc[df["Churn"] == 0, "MonthlyCharges"].mean())

    # Top high-exposure segments (minimum 50 customers for stability)
    segment_df = (
        df.groupby(["Contract", "InternetService", "TenureGroup"], observed=False)["Churn"]
        .agg(Customers="count", Churned="sum")
        .reset_index()
    )
    segment_df["ChurnRate (%)"] = (segment_df["Churned"] / segment_df["Customers"] * 100.0).round(2)
    segment_df = segment_df[segment_df["Customers"] >= 50].sort_values(
        by=["ChurnRate (%)", "Churned"], ascending=False
    )

    return {
        "contract_rates": contract_rates,
        "tenure_rates": tenure_rates,
        "payment_rates": payment_rates,
        "tech_support_rates": tech_support_rates,
        "internet_rates": internet_rates,
        "avg_monthly_churned": avg_monthly_churned,
        "avg_monthly_retained": avg_monthly_retained,
        "high_exposure_segments": segment_df.head(8),
    }
