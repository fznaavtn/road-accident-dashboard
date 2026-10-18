"""
Road Accident Cause Dashboard — Streamlit App
================================================
Two tabs: Home (public-facing) and Model Performance (technical).
Sidebar filters: Platform, Cause Category (no date or region filter).
Data source: static, pre-processed predictions (NOT real-time).
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import json
import os
import streamlit.components.v1 as components
from viz import class_table_html, confusion_matrix_html, metric_bars_html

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
    Loads the final predicted dataset.
    Expected columns: platform, cause_category, text_content
    """
    # Note: Update this to read_csv or read_excel if you aren't using .pkl
    df = pd.read_pickle("data/final_predictions.pkl") 
    return df

@st.cache_data
def load_model_data():
    """
    Loads the structured model metrics and confusion matrices from JSON.
    """
    with open("data/model_results.json", "r") as f:
        data = json.load(f)
    return data

# Load Data
df = load_predictions()
model_data = load_model_data()
labels = model_data["labels"]
all_models = model_data["models"]

# Separate model families for Tab 2
rf_models = [m for m in all_models if m["family"] == "Random Forest"]
dl_models = [m for m in all_models if m["family"] == "XLM-RoBERTa"]
best_overall = max(all_models, key=lambda x: x["metrics"]["Accuracy"])

# =====================================================================
# SIDEBAR FILTERS (Platform and Cause Category only)
# =====================================================================
st.sidebar.header("Filters")

platforms = st.sidebar.multiselect(
    "Platform",
    options=sorted(df["platform"].dropna().unique()),
    default=sorted(df["platform"].dropna().unique()),
)

cause_categories = st.sidebar.multiselect(
    "Cause Category",
    options=sorted(df["cause_category"].dropna().unique()),
    default=sorted(df["cause_category"].dropna().unique()),
)

# Apply filters once, reuse across tabs
filtered_df = df[
    df["platform"].isin(platforms)
    & df["cause_category"].isin(cause_categories)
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

    # Adjusted to 2 metrics instead of 3
    col1, col2 = st.columns(2)
    col1.metric("Total Posts Analyzed", f"{len(filtered_df):,}")
    col2.metric("Platforms Covered", filtered_df["platform"].nunique())

    st.markdown("### Cause Category Distribution")
    cause_counts = filtered_df["cause_category"].value_counts().reset_index()
    cause_counts.columns = ["Cause Category", "Count"]
    fig_cause = px.bar(
        cause_counts, x="Cause Category", y="Count",
        color="Cause Category", text="Count",
    )
    fig_cause.update_layout(showlegend=False)
    st.plotly_chart(fig_cause, use_container_width=True)

    st.markdown("### Distribution by Platform")
    platform_counts = filtered_df["platform"].value_counts().reset_index()
    platform_counts.columns = ["Platform", "Count"]
    fig_platform = px.pie(platform_counts, names="Platform", values="Count", hole=0.4)
    st.plotly_chart(fig_platform, use_container_width=True)

    st.markdown("### 📝 Sample Social Media Posts")
    st.caption("A closer look at the actual text and how the model classified it.")

    # Limit to 10 so the page doesn't get overwhelmingly long
    sample_df = filtered_df.head(10) 

    # Emojis to give visual flair based on the platform
    platform_emojis = {
        "X": "🐦",
        "Twitter": "🐦",
        "Reddit": "🤖",
        "Facebook": "📘"
    }

    if sample_df.empty:
        st.info("No posts match the current filters.")
    else:
        for _, row in sample_df.iterrows():
            platform = str(row.get("platform", "Unknown"))
            cause = str(row.get("cause_category", "Unknown"))
            title = str(row.get("post_title", ""))
            text = str(row.get("text_content", ""))
            
            emoji = platform_emojis.get(platform, "💬")
            
            # Create a visual card for each post
            with st.container(border=True):
                # Header row: Platform on the left, Classification tag on the right
                head_col1, head_col2 = st.columns([3, 1])
                with head_col1:
                    st.markdown(f"**{emoji} {platform}**")
                with head_col2:
                    st.success(f"🎯 **{cause}**") 
                
                # Display title if it exists and isn't blank
                if pd.notna(title) and title.strip() and title.lower() != "nan":
                    st.markdown(f"##### {title}")
                
                # Display text in a blockquote format so it reads like a real post
                st.markdown(f"> {text}")

# ---------------------------------------------------------------------
# TAB 2: MODEL PERFORMANCE (technical)
# ---------------------------------------------------------------------
with tab_model:
    st.title("Model Performance & Comparison")
    st.caption("Technical evaluation across Baseline (Random Forest) and Deep Learning (XLM-RoBERTa) models.")

    # 1. OVERALL CHAMPION BANNER
    st.subheader("🏆 Best Performing Model Overall")
    winner_col1, winner_col2 = st.columns([1, 2])
    
    with winner_col1:
        st.success(f"**Winner: {best_overall['name']}**")
        st.caption(f"Family: {best_overall['family']} | Tag: {best_overall.get('tag', 'N/A')}")
        
        m1, m2 = st.columns(2)
        m1.metric("Accuracy", f"{best_overall['metrics']['Accuracy']:.2f}%")
        m2.metric("Weighted F1", f"{best_overall['metrics']['F1 (Weighted)']:.2f}%")
        
        m3, m4 = st.columns(2)
        m3.metric("Macro F1", f"{best_overall['metrics']['F1 (Macro)']:.2f}%")
        m4.metric("Recall", f"{best_overall['metrics']['Recall (Weighted)']:.2f}%")

    with winner_col2:
        # Per-class performance table for the overall winner
        table_html, table_h = class_table_html(
            best_overall["report"], labels, 
            title=f"Per-Class Breakdown ({best_overall['name']})",
            subtitle="Precision, recall, and support across all target categories."
        )
        components.html(table_html, height=table_h)

    st.markdown("---")

    # 2. COMPARISON SECTIONS
    view_selection = st.radio(
        "Select Comparison View",
        options=["Baseline Comparison (Random Forest)", "Deep Learning Comparison (XLM-RoBERTa)", "All Models Benchmark"],
        horizontal=True
    )

    if view_selection == "Baseline Comparison (Random Forest)":
        st.markdown("### Baseline Family: Random Forest")
        bars_html, bars_h = metric_bars_html(
            rf_models,
            title="Random Forest Configuration Metrics",
            subtitle="Default baseline vs. hyperparameter-tuned variants"
        )
        components.html(bars_html, height=bars_h)

        # Confusion Matrix selector for RF models that have matrices
        rf_with_cm = [m for m in rf_models if m.get("confusion_matrix") is not None]
        if rf_with_cm:
            st.markdown("#### Confusion Matrix")
            selected_rf_cm = st.selectbox("Select RF Model", options=[m["name"] for m in rf_with_cm])
            chosen_model = next(m for m in rf_with_cm if m["name"] == selected_rf_cm)
            cm_html, cm_h = confusion_matrix_html(
                chosen_model["confusion_matrix"], labels,
                title=f"Confusion Matrix: {chosen_model['name']}"
            )
            components.html(cm_html, height=cm_h)

    elif view_selection == "Deep Learning Comparison (XLM-RoBERTa)":
        st.markdown("### Deep Learning Family: XLM-RoBERTa")
        bars_html, bars_h = metric_bars_html(
            dl_models,
            title="XLM-RoBERTa Tuning Comparison",
            subtitle="Comparing learning rates (LR 5e-05 vs LR 3e-05)"
        )
        components.html(bars_html, height=bars_h)

        dl_with_cm = [m for m in dl_models if m.get("confusion_matrix") is not None]
        if dl_with_cm:
            st.markdown("#### Confusion Matrix")
            selected_dl_cm = st.selectbox("Select Deep Learning Model", options=[m["name"] for m in dl_with_cm])
            chosen_model = next(m for m in dl_with_cm if m["name"] == selected_dl_cm)
            cm_html, cm_h = confusion_matrix_html(
                chosen_model["confusion_matrix"], labels,
                title=f"Confusion Matrix: {chosen_model['name']}"
            )
            components.html(cm_html, height=cm_h)
        else:
            st.info("No confusion matrix array stored in JSON for XLM-RoBERTa configurations.")

    else:
        st.markdown("### Overall Benchmark (Baseline vs. Deep Learning)")
        bars_html, bars_h = metric_bars_html(
            all_models,
            title="Full Model Benchmark",
            subtitle="Comparing all tested baseline and transformer setups"
        )
        components.html(bars_html, height=bars_h)
