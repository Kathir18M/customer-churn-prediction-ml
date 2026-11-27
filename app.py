"""Customer Churn Prediction & Retention Analytics Streamlit Application."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import confusion_matrix, precision_recall_curve

from src.analytics import (
    CHURN_PREDICTIONS_PATH,
    CLEANED_DATA_PATH,
    FEATURE_IMPORTANCE_PATH,
    MODEL_COMPARISON_PATH,
    calculate_churn_summary,
    calculate_kpis,
    compute_service_adoption,
    filter_customer_data,
    generate_business_insights,
    load_csv_safe,
    load_customer_data,
)
from src.prediction import (
    CATEGORICAL_OPTIONS,
    DEFAULT_MODEL_PATH,
    get_example_batch_template,
    load_model_artifact,
    predict_batch,
    predict_single,
)

# ---------------------------------------------------------------------------
# Page Configuration & Theme Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Customer Churn Prediction & Retention Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

PALETTE = {
    "bg": "#0B1220",
    "surface": "#111A2E",
    "border": "#1E293B",
    "text": "#F8FAFC",
    "muted": "#94A3B8",
    "primary": "#38BDF8",
    "retained": "#10B981",
    "churned": "#EF4444",
    "warning": "#F59E0B",
}

st.markdown(
    f"""
    <style>
    .stApp {{
        background-color: {PALETTE["bg"]};
        color: {PALETTE["text"]};
    }}
    section[data-testid="stSidebar"] {{
        background-color: {PALETTE["surface"]};
        border-right: 1px solid {PALETTE["border"]};
    }}
    .kpi-card {{
        background-color: {PALETTE["surface"]};
        border: 1px solid {PALETTE["border"]};
        border-top: 3px solid {PALETTE["primary"]};
        border-radius: 10px;
        padding: 16px 18px;
        margin-bottom: 10px;
    }}
    .kpi-label {{
        color: {PALETTE["muted"]};
        font-size: 0.82rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 6px;
    }}
    .kpi-value {{
        color: {PALETTE["text"]};
        font-size: 1.7rem;
        font-weight: 700;
        line-height: 1.15;
    }}
    .kpi-sub {{
        color: {PALETTE["muted"]};
        font-size: 0.78rem;
        margin-top: 4px;
    }}
    .insight-box {{
        background-color: {PALETTE["surface"]};
        border: 1px solid {PALETTE["border"]};
        border-left: 4px solid {PALETTE["primary"]};
        border-radius: 8px;
        padding: 14px 18px;
        margin-top: 8px;
        margin-bottom: 12px;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


def style_fig(fig: go.Figure, title: str | None = None) -> go.Figure:
    """Apply consistent dark navy styling to Plotly figures."""
    if title:
        fig.update_layout(title=dict(text=title, font=dict(size=16, color=PALETTE["text"])))
    fig.update_layout(
        paper_bgcolor=PALETTE["surface"],
        plot_bgcolor=PALETTE["surface"],
        font=dict(color=PALETTE["text"], size=12),
        margin=dict(l=30, r=20, t=50, b=35),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=PALETTE["text"])),
    )
    fig.update_xaxes(gridcolor=PALETTE["border"], zerolinecolor=PALETTE["border"])
    fig.update_yaxes(gridcolor=PALETTE["border"], zerolinecolor=PALETTE["border"])
    return fig


def render_kpi_card(label: str, value: str, sub: str = "", accent: str | None = None) -> None:
    """Render a styled KPI card."""
    border_color = accent or PALETTE["primary"]
    st.markdown(
        f"""
        <div class="kpi-card" style="border-top-color: {border_color};">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Cached Data & Model Loaders
# ---------------------------------------------------------------------------
@st.cache_resource
def get_model_artifact():
    return load_model_artifact(DEFAULT_MODEL_PATH)


@st.cache_data
def get_customer_data():
    return load_customer_data(CLEANED_DATA_PATH)


@st.cache_data
def get_model_comparison():
    return load_csv_safe(MODEL_COMPARISON_PATH)


@st.cache_data
def get_feature_importance():
    return load_csv_safe(FEATURE_IMPORTANCE_PATH)


@st.cache_data
def get_churn_predictions():
    return load_csv_safe(CHURN_PREDICTIONS_PATH)


# ---------------------------------------------------------------------------
# Sidebar Navigation
# ---------------------------------------------------------------------------
st.sidebar.title("Churn Analytics")
st.sidebar.caption("Telco Customer Retention Platform")

PAGES = [
    "Executive Overview",
    "Customer Analytics",
    "Single Customer Prediction",
    "Batch Customer Prediction",
    "Model Performance",
    "Feature Importance",
    "Business Insights & Strategy",
    "About Project",
]
selected_page = st.sidebar.radio("Navigation", PAGES)

# Load model artifact safely for sidebar status
artifact = None
model_error = None
try:
    artifact = get_model_artifact()
    st.sidebar.success(
        f"Model Ready: {artifact['model_name']}\n\n"
        f"Decision Threshold: {artifact['threshold']:.3f}"
    )
except Exception as exc:
    model_error = str(exc)
    st.sidebar.error(f"Model Load Issue: {model_error}")


def require_customer_data() -> pd.DataFrame | None:
    try:
        return get_customer_data()
    except Exception as exc:
        st.error(f"Unable to load customer dataset (`{CLEANED_DATA_PATH}`): {exc}")
        return None


# ---------------------------------------------------------------------------
# PAGE 1 — EXECUTIVE OVERVIEW
# ---------------------------------------------------------------------------
def page_executive_overview() -> None:
    st.title("Customer Churn Prediction & Retention Analytics")
    st.markdown(
        "Executive overview of customer retention, churn exposure, and revenue-linked "
        "subscription patterns across the telecommunications customer base."
    )

    df = require_customer_data()
    if df is None:
        return

    kpis = calculate_kpis(df)
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    with c1:
        render_kpi_card("Total Customers", f"{kpis['total_customers']:,}", "Active & churned accounts")
    with c2:
        render_kpi_card(
            "Churned Customers",
            f"{kpis['churned_customers']:,}",
            "Lost accounts",
            accent=PALETTE["churned"],
        )
    with c3:
        render_kpi_card(
            "Retained Customers",
            f"{kpis['retained_customers']:,}",
            "Active accounts",
            accent=PALETTE["retained"],
        )
    with c4:
        render_kpi_card(
            "Overall Churn Rate",
            f"{kpis['churn_rate']:.2f}%",
            "Share of total customers",
            accent=PALETTE["warning"],
        )
    with c5:
        render_kpi_card(
            "Avg Monthly Charges",
            f"${kpis['avg_monthly_charges']:.2f}",
            "Per customer / month",
        )
    with c6:
        render_kpi_card(
            "Avg Customer Tenure",
            f"{kpis['avg_tenure']:.1f} mo",
            "Mean account age",
        )

    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        counts = df["ChurnLabel"].value_counts().reset_index()
        counts.columns = ["Status", "Customers"]
        fig = px.bar(
            counts,
            x="Status",
            y="Customers",
            color="Status",
            text="Customers",
            color_discrete_map={"Retained": PALETTE["retained"], "Churned": PALETTE["churned"]},
        )
        fig.update_traces(textposition="outside")
        st.plotly_chart(style_fig(fig, "Churn vs Retained Customers"), use_container_width=True)

    with col2:
        fig = px.pie(
            counts,
            names="Status",
            values="Customers",
            hole=0.52,
            color="Status",
            color_discrete_map={"Retained": PALETTE["retained"], "Churned": PALETTE["churned"]},
        )
        fig.update_traces(textinfo="percent+label")
        st.plotly_chart(style_fig(fig, "Churn Distribution"), use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        contract_df = calculate_churn_summary(df, "Contract")
        fig = px.bar(
            contract_df,
            x="Contract",
            y=["Retained", "Churned"],
            barmode="group",
            color_discrete_map={"Retained": PALETTE["retained"], "Churned": PALETTE["churned"]},
        )
        st.plotly_chart(style_fig(fig, "Churn by Contract Type"), use_container_width=True)

    with col4:
        internet_df = calculate_churn_summary(df, "InternetService")
        fig = px.bar(
            internet_df,
            x="InternetService",
            y=["Retained", "Churned"],
            barmode="group",
            color_discrete_map={"Retained": PALETTE["retained"], "Churned": PALETTE["churned"]},
        )
        st.plotly_chart(style_fig(fig, "Churn by Internet Service"), use_container_width=True)

    col5, col6 = st.columns(2)
    with col5:
        payment_df = calculate_churn_summary(df, "PaymentMethod")
        fig = px.bar(
            payment_df,
            x="PaymentMethod",
            y=["Retained", "Churned"],
            barmode="group",
            color_discrete_map={"Retained": PALETTE["retained"], "Churned": PALETTE["churned"]},
        )
        fig.update_xaxes(tickangle=15)
        st.plotly_chart(style_fig(fig, "Churn by Payment Method"), use_container_width=True)

    with col6:
        fig = px.histogram(
            df,
            x="tenure",
            color="ChurnLabel",
            nbins=24,
            barmode="overlay",
            opacity=0.75,
            color_discrete_map={"Retained": PALETTE["retained"], "Churned": PALETTE["churned"]},
            labels={"tenure": "Tenure (Months)", "ChurnLabel": "Status"},
        )
        st.plotly_chart(style_fig(fig, "Customer Tenure Distribution"), use_container_width=True)

    # Business interpretation grounded in actual data
    contract_rates = calculate_churn_summary(df, "Contract").set_index("Contract")["ChurnRate"]
    mtm_rate = contract_rates.get("Month-to-month", 0.0)
    two_yr_rate = contract_rates.get("Two year", 0.0)
    st.markdown(
        f"""
        <div class="insight-box">
            <strong>Business Interpretation:</strong> Across {kpis['total_customers']:,} customers,
            {kpis['churned_customers']:,} ({kpis['churn_rate']:.2f}%) have churned. Churn is heavily
            concentrated among <strong>Month-to-month</strong> contracts ({mtm_rate:.2f}% churn rate)
            compared with <strong>Two year</strong> contracts ({two_yr_rate:.2f}%), and is most
            pronounced during the early months of customer tenure.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# PAGE 2 — CUSTOMER ANALYTICS
# ---------------------------------------------------------------------------
def page_customer_analytics() -> None:
    st.title("Customer Analytics & Segmentation")
    st.markdown("Filter customer segments to explore churn rates, service adoption, and billing patterns.")

    df = require_customer_data()
    if df is None:
        return

    with st.expander("Filter Customer Segments", expanded=True):
        f1, f2, f3 = st.columns(3)
        with f1:
            contracts = st.multiselect(
                "Contract Type",
                options=sorted(df["Contract"].unique()),
                default=sorted(df["Contract"].unique()),
            )
            internet_services = st.multiselect(
                "Internet Service",
                options=sorted(df["InternetService"].unique()),
                default=sorted(df["InternetService"].unique()),
            )
        with f2:
            payment_methods = st.multiselect(
                "Payment Method",
                options=sorted(df["PaymentMethod"].unique()),
                default=sorted(df["PaymentMethod"].unique()),
            )
            tenure_options = ["0-12 Months", "13-24 Months", "25-48 Months", "49-72 Months"]
            tenure_groups = st.multiselect(
                "Tenure Group",
                options=tenure_options,
                default=tenure_options,
            )
        with f3:
            churn_statuses = st.multiselect(
                "Churn Status",
                options=["Retained", "Churned"],
                default=["Retained", "Churned"],
            )
            min_charge = float(df["MonthlyCharges"].min())
            max_charge = float(df["MonthlyCharges"].max())
            charge_range = st.slider(
                "Monthly Charges ($)",
                min_value=min_charge,
                max_value=max_charge,
                value=(min_charge, max_charge),
            )

    filtered = filter_customer_data(
        df,
        contracts=contracts,
        internet_services=internet_services,
        payment_methods=payment_methods,
        tenure_groups=tenure_groups,
        churn_statuses=churn_statuses,
        monthly_charge_range=charge_range,
    )

    if filtered.empty:
        st.warning("No customers match the selected filters. Adjust one or more filter criteria.")
        return

    kpis = calculate_kpis(filtered)
    st.caption(
        f"Showing **{kpis['total_customers']:,}** customers | "
        f"Churn Rate: **{kpis['churn_rate']:.2f}%** | "
        f"Avg Monthly Charges: **${kpis['avg_monthly_charges']:.2f}**"
    )

    c1, c2 = st.columns(2)
    with c1:
        summary = calculate_churn_summary(filtered, "Contract")
        fig = px.bar(
            summary,
            x="Contract",
            y="ChurnRate",
            text="ChurnRate",
            color="ChurnRate",
            color_continuous_scale="Reds",
            labels={"ChurnRate": "Churn Rate (%)"},
        )
        fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        st.plotly_chart(style_fig(fig, "Churn Rate by Contract Type"), use_container_width=True)

    with c2:
        summary = calculate_churn_summary(filtered, "TenureGroup")
        fig = px.bar(
            summary,
            x="TenureGroup",
            y="ChurnRate",
            text="ChurnRate",
            color="ChurnRate",
            color_continuous_scale="Reds",
            labels={"ChurnRate": "Churn Rate (%)"},
        )
        fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        st.plotly_chart(style_fig(fig, "Churn Rate by Tenure Group"), use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        summary = calculate_churn_summary(filtered, "PaymentMethod")
        fig = px.bar(
            summary,
            x="PaymentMethod",
            y=["Retained", "Churned"],
            barmode="group",
            color_discrete_map={"Retained": PALETTE["retained"], "Churned": PALETTE["churned"]},
        )
        fig.update_xaxes(tickangle=15)
        st.plotly_chart(style_fig(fig, "Churn by Payment Method"), use_container_width=True)

    with c4:
        summary = calculate_churn_summary(filtered, "InternetService")
        fig = px.bar(
            summary,
            x="InternetService",
            y=["Retained", "Churned"],
            barmode="group",
            color_discrete_map={"Retained": PALETTE["retained"], "Churned": PALETTE["churned"]},
        )
        st.plotly_chart(style_fig(fig, "Churn by Internet Service"), use_container_width=True)

    c5, c6 = st.columns(2)
    with c5:
        summary = calculate_churn_summary(filtered, "TechSupport")
        fig = px.bar(
            summary,
            x="TechSupport",
            y="ChurnRate",
            text="ChurnRate",
            color="TechSupport",
            labels={"ChurnRate": "Churn Rate (%)"},
        )
        fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        st.plotly_chart(style_fig(fig, "Churn Rate by Tech Support"), use_container_width=True)

    with c6:
        fig = px.box(
            filtered,
            x="ChurnLabel",
            y="MonthlyCharges",
            color="ChurnLabel",
            color_discrete_map={"Retained": PALETTE["retained"], "Churned": PALETTE["churned"]},
            labels={"ChurnLabel": "Status", "MonthlyCharges": "Monthly Charges ($)"},
        )
        st.plotly_chart(style_fig(fig, "Monthly Charges vs Churn"), use_container_width=True)

    c7, c8 = st.columns(2)
    with c7:
        fig = px.box(
            filtered,
            x="ChurnLabel",
            y="TotalCharges",
            color="ChurnLabel",
            color_discrete_map={"Retained": PALETTE["retained"], "Churned": PALETTE["churned"]},
            labels={"ChurnLabel": "Status", "TotalCharges": "Total Charges ($)"},
        )
        st.plotly_chart(style_fig(fig, "Total Charges vs Churn"), use_container_width=True)

    with c8:
        adoption_df = compute_service_adoption(filtered)
        fig = px.bar(
            adoption_df,
            x="Service",
            y="Adoption Rate (%)",
            text="Adoption Rate (%)",
            color="Churn Rate (Subscribed %)",
            color_continuous_scale="Tealrose",
        )
        fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig.update_xaxes(tickangle=20)
        st.plotly_chart(style_fig(fig, "Customer Service Adoption"), use_container_width=True)


# ---------------------------------------------------------------------------
# PAGE 3 — SINGLE CUSTOMER CHURN PREDICTION
# ---------------------------------------------------------------------------
def page_single_prediction() -> None:
    st.title("Single Customer Churn Prediction")
    st.markdown(
        "Enter a customer's profile below to estimate churn probability using the trained "
        "model pipeline and tuned decision threshold."
    )

    if artifact is None:
        st.error(f"Cannot run predictions because the model artifact failed to load: {model_error}")
        return

    with st.form("single_customer_form"):
        st.subheader("1. Demographics")
        d1, d2, d3, d4 = st.columns(4)
        with d1:
            gender = st.selectbox("Gender", CATEGORICAL_OPTIONS["gender"])
        with d2:
            senior_label = st.selectbox("Senior Citizen", ["No (0)", "Yes (1)"])
            senior_citizen = 1 if senior_label.startswith("Yes") else 0
        with d3:
            partner = st.selectbox("Partner", CATEGORICAL_OPTIONS["Partner"])
        with d4:
            dependents = st.selectbox("Dependents", CATEGORICAL_OPTIONS["Dependents"])

        st.subheader("2. Subscribed Services")
        s1, s2, s3, s4 = st.columns(4)
        with s1:
            phone_service = st.selectbox("Phone Service", CATEGORICAL_OPTIONS["PhoneService"])
            multiple_lines = st.selectbox("Multiple Lines", CATEGORICAL_OPTIONS["MultipleLines"])
        with s2:
            internet_service = st.selectbox("Internet Service", CATEGORICAL_OPTIONS["InternetService"])
            online_security = st.selectbox("Online Security", CATEGORICAL_OPTIONS["OnlineSecurity"])
        with s3:
            online_backup = st.selectbox("Online Backup", CATEGORICAL_OPTIONS["OnlineBackup"])
            device_protection = st.selectbox("Device Protection", CATEGORICAL_OPTIONS["DeviceProtection"])
        with s4:
            tech_support = st.selectbox("Tech Support", CATEGORICAL_OPTIONS["TechSupport"])
            streaming_tv = st.selectbox("Streaming TV", CATEGORICAL_OPTIONS["StreamingTV"])
        streaming_movies = st.selectbox("Streaming Movies", CATEGORICAL_OPTIONS["StreamingMovies"])

        st.subheader("3. Account & Billing")
        b1, b2, b3 = st.columns(3)
        with b1:
            tenure = st.number_input("Tenure (Months)", min_value=0, max_value=72, value=12, step=1)
            contract = st.selectbox("Contract", CATEGORICAL_OPTIONS["Contract"])
        with b2:
            paperless_billing = st.selectbox("Paperless Billing", CATEGORICAL_OPTIONS["PaperlessBilling"])
            payment_method = st.selectbox("Payment Method", CATEGORICAL_OPTIONS["PaymentMethod"])
        with b3:
            monthly_charges = st.number_input(
                "Monthly Charges ($)", min_value=0.0, max_value=500.0, value=70.0, step=0.5
            )
            total_charges = st.number_input(
                "Total Charges ($)", min_value=0.0, max_value=20000.0, value=840.0, step=10.0
            )

        submitted = st.form_submit_button("Predict Churn", type="primary", use_container_width=True)

    if submitted:
        customer_payload = {
            "gender": gender,
            "SeniorCitizen": senior_citizen,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": int(tenure),
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless_billing,
            "PaymentMethod": payment_method,
            "MonthlyCharges": float(monthly_charges),
            "TotalCharges": float(total_charges),
        }

        try:
            result = predict_single(customer_payload, artifact)
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
            return

        prob = result["churn_probability"]
        thresh = result["threshold"]
        risk = result["risk_level"]
        pred_label = result["predicted_label"]

        st.markdown("---")
        r1, r2 = st.columns([1, 1.3])
        with r1:
            accent = PALETTE["churned"] if result["predicted_churn"] == 1 else PALETTE["retained"]
            render_kpi_card(
                "Predicted Status",
                pred_label,
                f"Decision threshold: {thresh * 100:.1f}%",
                accent=accent,
            )
            render_kpi_card("Churn Probability", f"{prob * 100:.2f}%", f"Model: {result['model_name']}")
            risk_color = (
                PALETTE["churned"]
                if risk == "High Risk"
                else (PALETTE["warning"] if risk == "Medium Risk" else PALETTE["retained"])
            )
            render_kpi_card("Risk Category", risk, "Low <= 30% | Medium 30-60% | High > 60%", accent=risk_color)

        with r2:
            gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=prob * 100,
                    number={"suffix": "%", "valueformat": ".2f"},
                    title={"text": "Churn Probability Gauge"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": PALETTE["primary"]},
                        "steps": [
                            {"range": [0, 30], "color": "rgba(16, 185, 129, 0.25)"},
                            {"range": [30, 60], "color": "rgba(245, 158, 11, 0.25)"},
                            {"range": [60, 100], "color": "rgba(239, 68, 68, 0.25)"},
                        ],
                        "threshold": {
                            "line": {"color": "#FFFFFF", "width": 3},
                            "thickness": 0.8,
                            "value": thresh * 100,
                        },
                    },
                )
            )
            st.plotly_chart(style_fig(gauge), use_container_width=True)

        st.info(
            "Note: This prediction is a statistical estimate generated by the trained machine learning "
            "model based on historical patterns, not a guarantee of customer behavior."
        )

        with st.expander("View Prepared Model Input Row (23 Exact Features)"):
            st.dataframe(result["prepared_features"], use_container_width=True)


# ---------------------------------------------------------------------------
# PAGE 4 — BATCH CUSTOMER PREDICTION
# ---------------------------------------------------------------------------
def page_batch_prediction() -> None:
    st.title("Batch Customer Churn Prediction")
    st.markdown(
        "Upload a customer CSV file to score churn probability, predicted churn status, and risk "
        "tier across multiple accounts simultaneously."
    )

    if artifact is None:
        st.error(f"Cannot run batch predictions because the model artifact failed to load: {model_error}")
        return

    template_df = get_example_batch_template()
    st.download_button(
        label="Download Example Input CSV Template",
        data=template_df.to_csv(index=False).encode("utf-8"),
        file_name="telco_batch_prediction_template.csv",
        mime="text/csv",
    )

    uploaded_file = st.file_uploader("Upload Customer CSV", type=["csv"])
    if uploaded_file is None:
        st.info("Upload a CSV matching the template schema to generate batch predictions.")
        return

    try:
        raw_df = pd.read_csv(uploaded_file)
    except Exception as exc:
        st.error(f"Could not read the uploaded CSV file: {exc}")
        return

    try:
        scored_df = predict_batch(raw_df, artifact)
    except Exception as exc:
        st.error(f"Batch validation or prediction error: {exc}")
        return

    high_risk_count = int((scored_df["Risk Level"] == "High Risk").sum())
    predicted_churn_count = int((scored_df["Predicted Churn"] == "Yes").sum())
    avg_prob = float(scored_df["Churn Probability"].mean() * 100)

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Customers Scored", f"{len(scored_df):,}")
    with k2:
        render_kpi_card("Predicted Churn", f"{predicted_churn_count:,}", accent=PALETTE["warning"])
    with k3:
        render_kpi_card("High Risk Customers", f"{high_risk_count:,}", accent=PALETTE["churned"])
    with k4:
        render_kpi_card("Avg Churn Probability", f"{avg_prob:.2f}%")

    risk_counts = scored_df["Risk Level"].value_counts().reset_index()
    risk_counts.columns = ["Risk Level", "Customers"]
    fig = px.bar(
        risk_counts,
        x="Risk Level",
        y="Customers",
        color="Risk Level",
        text="Customers",
        color_discrete_map={
            "Low Risk": PALETTE["retained"],
            "Medium Risk": PALETTE["warning"],
            "High Risk": PALETTE["churned"],
        },
    )
    fig.update_traces(textposition="outside")
    st.plotly_chart(style_fig(fig, "Batch Risk Level Distribution"), use_container_width=True)

    st.subheader("Prediction Results")
    st.dataframe(scored_df, use_container_width=True)

    st.download_button(
        label="Download Completed Predictions CSV",
        data=scored_df.to_csv(index=False).encode("utf-8"),
        file_name="customer_churn_batch_predictions.csv",
        mime="text/csv",
        type="primary",
    )


# ---------------------------------------------------------------------------
# PAGE 5 — MODEL PERFORMANCE
# ---------------------------------------------------------------------------
def page_model_performance() -> None:
    st.title("Model Performance & Evaluation")
    st.markdown("Actual saved test evaluation metrics, confusion matrix, and model comparison.")

    if artifact is None:
        st.error(f"Model artifact unavailable: {model_error}")
        return

    metrics = artifact["metrics"]
    st.info(
        f"**Selected Model:** {artifact['model_name']}  |  "
        f"**Tuned Decision Threshold:** {artifact['threshold']:.4f}"
    )

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    with m1:
        render_kpi_card("Accuracy", f"{metrics['accuracy']:.4f}")
    with m2:
        render_kpi_card("Precision", f"{metrics['precision']:.4f}")
    with m3:
        render_kpi_card("Recall", f"{metrics['recall']:.4f}")
    with m4:
        render_kpi_card("F1 Score", f"{metrics['f1_score']:.4f}")
    with m5:
        render_kpi_card("ROC-AUC", f"{float(metrics['roc_auc']):.4f}")
    with m6:
        render_kpi_card("PR-AUC", f"{float(metrics['pr_auc']):.4f}")

    st.markdown("---")
    c1, c2 = st.columns(2)
    try:
        preds_df = get_churn_predictions()
        y_true = preds_df["Actual_Churn"].values
        y_pred = preds_df["Predicted_Churn"].values
        y_prob = preds_df["Churn_Probability"].values

        with c1:
            cm = confusion_matrix(y_true, y_pred)
            fig_cm = px.imshow(
                cm,
                text_auto=True,
                x=["Predicted: Stayed", "Predicted: Churned"],
                y=["Actual: Stayed", "Actual: Churned"],
                color_continuous_scale="Blues",
                aspect="auto",
            )
            st.plotly_chart(style_fig(fig_cm, "Test Set Confusion Matrix"), use_container_width=True)

        with c2:
            prec, rec, _ = precision_recall_curve(y_true, y_prob)
            fig_pr = go.Figure()
            fig_pr.add_trace(
                go.Scatter(
                    x=rec,
                    y=prec,
                    mode="lines",
                    name=f"PR Curve (AUC = {float(metrics['pr_auc']):.4f})",
                    line=dict(color=PALETTE["primary"], width=3),
                )
            )
            fig_pr.update_xaxes(title_text="Recall")
            fig_pr.update_yaxes(title_text="Precision")
            st.plotly_chart(
                style_fig(fig_pr, "Test Set Precision-Recall Curve"), use_container_width=True
            )
    except Exception as exc:
        st.warning(f"Test predictions file unavailable for Confusion Matrix / PR Curve: {exc}")

    st.subheader("Validation Model Comparison")
    try:
        comp_df = get_model_comparison()
        st.dataframe(comp_df, use_container_width=True)
        melted = comp_df.melt(id_vars="Model", var_name="Metric", value_name="Score")
        fig_comp = px.bar(
            melted,
            x="Metric",
            y="Score",
            color="Model",
            barmode="group",
            text="Score",
        )
        fig_comp.update_traces(texttemplate="%{text:.3f}", textposition="outside")
        st.plotly_chart(
            style_fig(fig_comp, "Model Comparison Across Validation Metrics"), use_container_width=True
        )
    except Exception as exc:
        st.warning(f"Model comparison file unavailable: {exc}")


# ---------------------------------------------------------------------------
# PAGE 6 — FEATURE IMPORTANCE
# ---------------------------------------------------------------------------
def page_feature_importance() -> None:
    st.title("Feature Importance")
    st.markdown(
        "Permutation feature importance computed on the held-out test set using Average Precision "
        "(PR-AUC) scoring."
    )

    try:
        imp_df = get_feature_importance().sort_values(by="Importance", ascending=False).reset_index(drop=True)
    except Exception as exc:
        st.error(f"Unable to load feature importance data: {exc}")
        return

    top_n = st.radio("Select View", ["Top 10 Features", "Top 15 Features"], horizontal=True)
    n = 10 if top_n == "Top 10 Features" else 15
    subset = imp_df.head(n).sort_values(by="Importance", ascending=True)

    fig = px.bar(
        subset,
        x="Importance",
        y="Feature",
        orientation="h",
        text="Importance",
        color="Importance",
        color_continuous_scale="Blues",
    )
    fig.update_traces(texttemplate="%{text:.4f}", textposition="outside")
    st.plotly_chart(style_fig(fig, f"Top {n} Important Features"), use_container_width=True)

    st.subheader("Feature Importance Ranking Table")
    ranked = imp_df.copy()
    ranked.insert(0, "Rank", range(1, len(ranked) + 1))
    st.dataframe(ranked, use_container_width=True)

    st.info(
        "Interpretation Note: Feature importance measures how much a feature contributes to the "
        "model's predictive accuracy when permuted. It indicates predictive usefulness, not causation."
    )


# ---------------------------------------------------------------------------
# PAGE 7 — BUSINESS INSIGHTS & RETENTION STRATEGY
# ---------------------------------------------------------------------------
def page_business_insights() -> None:
    st.title("Business Insights & Retention Strategy")
    st.markdown("Data-backed churn findings from the customer dataset and recommended retention actions.")

    df = require_customer_data()
    if df is None:
        return

    insights = generate_business_insights(df)
    c_rates = insights["contract_rates"]
    t_rates = insights["tenure_rates"]
    p_rates = insights["payment_rates"]
    ts_rates = insights["tech_support_rates"]

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Key Data-Backed Findings")
        st.markdown(
            f"""
            - **Contract Type:** Month-to-month customers churn at **{c_rates.get('Month-to-month', 0):.2f}%**,
              compared with **{c_rates.get('One year', 0):.2f}%** for one-year and
              **{c_rates.get('Two year', 0):.2f}%** for two-year contracts.
            - **Customer Tenure:** New customers (**0-12 Months**) have a **{t_rates.get('0-12 Months', 0):.2f}%**
              churn rate, compared with **{t_rates.get('49-72 Months', 0):.2f}%** for tenured accounts (49-72 Months).
            - **Payment Method:** Customers paying via **Electronic check** churn at
              **{p_rates.get('Electronic check', 0):.2f}%**, higher than automatic bank transfer
              (**{p_rates.get('Bank transfer (automatic)', 0):.2f}%**) and credit card
              (**{p_rates.get('Credit card (automatic)', 0):.2f}%**).
            - **Tech Support:** Customers without **Tech Support** churn at
              **{ts_rates.get('No', 0):.2f}%**, versus **{ts_rates.get('Yes', 0):.2f}%** for those
              with Tech Support.
            - **Monthly Charges:** Churned customers pay an average of
              **${insights['avg_monthly_churned']:.2f}/month**, compared with
              **${insights['avg_monthly_retained']:.2f}/month** for retained customers.
            """
        )

    with col2:
        st.subheader("Recommended Retention Strategies")
        st.markdown(
            """
            - **Early Onboarding Support:** Prioritize proactive check-ins and guided setup during the
              first 90 days for customers in the 0-12 month cohort.
            - **Contract Renewal Offers:** Present targeted incentives (e.g., loyalty discounts or
              service bundles) to migrate month-to-month customers onto 1-year or 2-year agreements.
            - **Technical Support Outreach:** Bundle or promote Tech Support and Online Security for
              Fiber optic and higher-bill subscribers.
            - **Payment Friction Reduction:** Encourage Electronic check users to switch to automatic
              bank transfer or credit card billing.
            - **Personalized Retention Campaigns:** Use the model's churn probability and High Risk
              flag to prioritize outreach budgets toward the highest-risk accounts.
            """
        )

    st.subheader("Highest Churn-Exposure Customer Segments (Minimum 50 Customers)")
    st.dataframe(insights["high_exposure_segments"], use_container_width=True)


# ---------------------------------------------------------------------------
# PAGE 8 — ABOUT PROJECT
# ---------------------------------------------------------------------------
def page_about_project() -> None:
    st.title("About Project")
    st.subheader("Customer Churn Prediction & Retention Analytics Using Machine Learning")

    st.markdown(
        """
        **Dataset:** IBM Telco Customer Churn Sample Dataset (7,043 customer records, 21 raw columns,
        23 model input features after feature engineering).

        **Tools & Stack:** Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, Plotly,
        Streamlit, Joblib, Google Colab.

        **Machine Learning Models Evaluated:** Logistic Regression (selected production model) and
        Random Forest Classifier.
        """
    )

    st.subheader("End-to-End Project Workflow")
    workflow_steps = [
        "1. Dataset collection",
        "2. Data cleaning",
        "3. Exploratory data analysis",
        "4. Feature engineering",
        "5. Data preprocessing",
        "6. Model training",
        "7. Model comparison",
        "8. Threshold selection",
        "9. Model evaluation",
        "10. Customer risk prediction",
        "11. Business insights",
        "12. Dashboard development",
    ]
    for step in workflow_steps:
        st.markdown(f"- {step}")


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------
PAGE_DISPATCH = {
    "Executive Overview": page_executive_overview,
    "Customer Analytics": page_customer_analytics,
    "Single Customer Prediction": page_single_prediction,
    "Batch Customer Prediction": page_batch_prediction,
    "Model Performance": page_model_performance,
    "Feature Importance": page_feature_importance,
    "Business Insights & Strategy": page_business_insights,
    "About Project": page_about_project,
}

PAGE_DISPATCH[selected_page]()
