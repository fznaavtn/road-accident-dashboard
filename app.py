"""
Road Accident Cause Dashboard — Streamlit App
================================================
Two tabs: Home (public-facing) and Model Performance (technical).
Sidebar filters: Platform, Cause Category, State/Region (no date filter).
Data source: static, pre-processed predictions (NOT real-time).
"""

import streamlit as st
import pandas as pd
import plotly.express as px
from PIL import Image
import os

# =====================================================================
# PAGE CONFIG
# =====================================================================
st.set_page_config(
    page_title="Road Accident Cause Dashboard",
    page_icon="🚧",
    layout="wide",
)

# =====================================================================
# DATA LOADING (cached — static, pre-processed data)
# =====================================================================
@st.cache_data
def load_predictions():
    """
    Loads the final predicted dataset. Replace path with your actual
    output file (e.g. from your XLM-R inference pipeline).
    Expected columns (adjust to match your actual schema):
        platform, cause_category, state_region, text_content,
        post_title, engagement_count, source_url
    """
    df = pd.read_pickle("data/final_predictions.pkl")
    return df

@st.cache_data
def load_model_metrics():
    """
    Loads your saved metrics CSVs (from the RF / XLM-R evaluation scripts).
    """
    rf_metrics = pd.read_csv("data/rf_model_comparison_metrics.csv", index_col=0)
    xlmr_metrics = pd.read_csv("data/xlmr_model_comparison_metrics.csv", index_col=0)
    return rf_metrics, xlmr_metrics

df = load_predictions()
rf_metrics, xlmr_metrics = load_model_metrics()

# =====================================================================
# SIDEBAR FILTERS (Platform, Cause Category, State/Region only)
# =====================================================================
st.sidebar.header("Filters")

platforms = st.sidebar.multiselect(
    "Platform",
    options=sorted(df["platform"].unique()),
    default=sorted(df["platform"].unique()),
)

cause_categories = st.sidebar.multiselect(
    "Cause Category",
    options=sorted(df["cause_category"].unique()),
    default=sorted(df["cause_category"].unique()),
)

regions = st.sidebar.multiselect(
    "State / Region",
    options=sorted(df["state_region"].dropna().unique()),
    default=sorted(df["state_region"].dropna().unique()),
)

# Apply filters once, reuse across tabs
filtered_df = df[
    df["platform"].isin(platforms)
    & df["cause_category"].isin(cause_categories)
    & df["state_region"].isin(regions)
]

st.sidebar.markdown("---")
st.sidebar.caption(
    "Note: This dashboard visualizes pre-processed, static prediction "
    "results. It does not update in real time."
)

# =====================================================================
# TABS
# =====================================================================
tab_home, tab_model = st.tabs(["🏠 Home", "📊 Model Performance"])

# ---------------------------------------------------------------------
# TAB 1: HOME (public-facing)
# ---------------------------------------------------------------------
with tab_home:
    st.title("Road Accident Cause Insights")
    st.caption("Predicted causes of road accidents from Malaysian social media (X, Reddit, Facebook)")

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Posts Analyzed", f"{len(filtered_df):,}")
    col2.metric("Platforms Covered", filtered_df["platform"].nunique())
    col3.metric("Regions Covered", filtered_df["state_region"].nunique())

    st.markdown("### Cause Category Distribution")
    cause_counts = filtered_df["cause_category"].value_counts().reset_index()
    cause_counts.columns = ["Cause Category", "Count"]
    fig_cause = px.bar(
        cause_counts, x="Cause Category", y="Count",
        color="Cause Category", text="Count",
    )
    fig_cause.update_layout(showlegend=False)
    st.plotly_chart(fig_cause, use_container_width=True)

    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("### Distribution by Platform")
        platform_counts = filtered_df["platform"].value_counts().reset_index()
        platform_counts.columns = ["Platform", "Count"]
        fig_platform = px.pie(platform_counts, names="Platform", values="Count", hole=0.4)
        st.plotly_chart(fig_platform, use_container_width=True)

    with col_b:
        st.markdown("### Top Regions")
        region_counts = filtered_df["state_region"].value_counts().head(10).reset_index()
        region_counts.columns = ["Region", "Count"]
        fig_region = px.bar(region_counts, x="Count", y="Region", orientation="h")
        st.plotly_chart(fig_region, use_container_width=True)

    st.markdown("### Sample Posts")
    display_cols = [c for c in ["platform", "cause_category", "state_region", "post_title", "text_content"] if c in filtered_df.columns]
    st.dataframe(filtered_df[display_cols].head(20), use_container_width=True)

# ---------------------------------------------------------------------
# TAB 2: MODEL PERFORMANCE (technical)
# ---------------------------------------------------------------------
with tab_model:
    st.title("Model Performance")
    st.caption("Technical evaluation metrics for the classification models")

    model_choice = st.selectbox(
        "Select Model Family",
        options=["Random Forest", "XLM-RoBERTa"],
    )

    if model_choice == "Random Forest":
        metrics_df = rf_metrics
        cm_files = {
            "RF (Baseline)": "images/confusion_matrix_rf_baseline.png",
            "RF (Tuned)": "images/confusion_matrix_rf_tuned.png",
            "RF (Exploratory Tuned)": "images/confusion_matrix_rf_exploratory_tuned.png",
        }
    else:
        metrics_df = xlmr_metrics
        cm_files = {
            "XLM-R (LR 3e-05)": "images/confusion_matrix_XLM-R_LR_3e-05.png",
            "XLM-R (LR 5e-05, Cited)": "images/confusion_matrix_XLM-R_LR_5e-05.png",
        }

    # Metric cards — Accuracy, Precision, Recall only (no standalone F1 card,
    # per project wireframe; F1 Macro/Weighted shown in the table/chart below).
    best_row = metrics_df.iloc[metrics_df["Accuracy"].astype(float).idxmax()] if not metrics_df.empty else None

    st.markdown("#### Best-Performing Configuration")
    if best_row is not None:
        c1, c2, c3 = st.columns(3)
        c1.metric("Accuracy", f"{best_row['Accuracy']:.2f}%")
        c2.metric("Precision (Weighted)", f"{best_row['Precision (Weighted)']:.2f}%")
        c3.metric("Recall (Weighted)", f"{best_row['Recall (Weighted)']:.2f}%")

    st.markdown("#### Full Metrics Comparison")
    st.dataframe(metrics_df.style.format("{:.2f}"), use_container_width=True)

    fig_metrics = px.bar(
        metrics_df.reset_index().melt(id_vars="index", var_name="Metric", value_name="Score"),
        x="index", y="Score", color="Metric", barmode="group",
    )
    fig_metrics.update_layout(xaxis_title="Model Configuration", yaxis_title="Score (%)")
    st.plotly_chart(fig_metrics, use_container_width=True)

    st.markdown("#### Confusion Matrix")
    cm_choice = st.selectbox("Select configuration", options=list(cm_files.keys()))
    cm_path = cm_files[cm_choice]
    if os.path.exists(cm_path):
        st.image(Image.open(cm_path), use_container_width=True)
    else:
        st.info(f"Confusion matrix image not found at `{cm_path}`. "
                f"Copy your saved PNG files into the `images/` folder.")