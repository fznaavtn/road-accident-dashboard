"""
Road Accident Cause Dashboard — Streamlit App
================================================
Two tabs: Home (public-facing) and Model Performance (technical).
Floating top filters: Platform, Cause Category.
Data source: static, pre-processed predictions (NOT real-time).
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import json

# =====================================================================
# PAGE CONFIG & CUSTOM MODERN TYPOGRAPHY
# =====================================================================
st.set_page_config(
    page_title="Road Accident Cause Dashboard",
    page_icon="🚧",
    layout="wide",
)

# Custom CSS for Modern Font (Inter) & Clean Floating Card Filter Styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif !important;
    }
    
    /* Sleek container style for top filters */
    .filter-container {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        padding: 16px 20px;
        border-radius: 12px;
        margin-bottom: 24px;
    }
</style>
""", unsafe_allow_html=True)

# =====================================================================
# DATA LOADING (cached — static, pre-processed data)
# =====================================================================
@st.cache_data
def load_predictions():
    # Replace with your actual data path if needed
    df = pd.read_pickle("data/final_predictions.pkl") 
    return df

@st.cache_data
def load_model_data():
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
# HELPER FUNCTIONS FOR VISUALIZATIONS
# =====================================================================
def render_metrics_comparison(model_list):
    """Renders a formatted dataframe and grouped bar chart for model comparisons."""
    records = []
    for m in model_list:
        metrics = m.get("metrics", {})
        records.append({
            "Model Name": m.get("name", "Unknown"),
            "Family": m.get("family", "Unknown"),
            "Accuracy": metrics.get("Accuracy", 0.0),
            "F1 (Weighted)": metrics.get("F1 (Weighted)", 0.0),
            "F1 (Macro)": metrics.get("F1 (Macro)", 0.0),
            "Recall": metrics.get("Recall (Weighted)", 0.0),
        })
    
    df_metrics = pd.DataFrame(records)
    metric_cols = ["Accuracy", "F1 (Weighted)", "F1 (Macro)", "Recall"]
    
    # Render Data Table
    st.markdown("#### 🔢 Metrics Summary")
    styled_df = df_metrics.style.format({col: "{:.2f}%" for col in metric_cols})
    st.dataframe(styled_df, use_container_width=True, hide_index=True)

    # Render Plotly Bar Chart
    st.markdown("#### 📊 Visual Comparison")
    df_melted = df_metrics.melt(
        id_vars=["Model Name", "Family"], value_vars=metric_cols,
        var_name="Metric", value_name="Score (%)"
    )
    
    fig = px.bar(
        df_melted, x="Model Name", y="Score (%)", color="Metric", 
        barmode="group", text="Score (%)", hover_data=["Family"]
    )
    fig.update_traces(texttemplate='%{text:.1f}', textposition='outside')
    fig.update_layout(
        xaxis_title="", yaxis_title="Score (%)",
        legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="right", x=1),
        margin=dict(t=60)
    )
    fig.update_yaxes(range=[0, min(100, df_melted["Score (%)"].max() + 15)])
    st.plotly_chart(fig, use_container_width=True)

def render_confusion_matrix(cm_data, class_labels, title="Confusion Matrix"):
    """Renders an interactive Plotly Heatmap for the Confusion Matrix."""
    fig = px.imshow(
        cm_data,
        labels=dict(x="Predicted Class", y="Actual Class", color="Count"),
        x=class_labels,
        y=class_labels,
        text_auto=True,
        color_continuous_scale="Blues",
        aspect="auto"
    )
    fig.update_layout(
        title=title,
        xaxis_title="Predicted Class",
        yaxis_title="Actual Class",
        margin=dict(t=40, l=120)
    )
    st.plotly_chart(fig, use_container_width=True)


# =====================================================================
# FLOATING TOP FILTERS (Instead of Sidebar)
# =====================================================================
st.markdown("### 🎛️ Dashboard Controls & Filters")
with st.container():
    st.markdown('<div class="filter-container">', unsafe_allow_html=True)
    f_col1, f_col2 = st.columns(2)
    
    with f_col1:
        platforms = st.multiselect(
            "Filter by Platform",
            options=sorted(df["platform"].dropna().unique()),
            default=sorted(df["platform"].dropna().unique()),
        )
        
    with f_col2:
        cause_categories = st.multiselect(
            "Filter by Cause Category",
            options=sorted(df["cause_category"].dropna().unique()),
            default=sorted(df["cause_category"].dropna().unique()),
        )
    st.markdown('</div>', unsafe_allow_html=True)

# Apply filters once, reuse across tabs
filtered_df = df[
    df["platform"].isin(platforms)
    & df["cause_category"].isin(cause_categories)
]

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

    # =====================================================================
    # VISUAL CARDS BLOCK FOR POSTS (Randomized Grid)
    # =====================================================================
    st.markdown("### 📝 Random Sample Feed")
    st.caption("A randomized look at the text data and model classifications. Change filters to pull a new batch.")

    sample_size = min(10, len(filtered_df))

    platform_emojis = {
        "X": "🐦",
        "Twitter": "🐦",
        "Reddit": "🤖",
        "Facebook": "📘"
    }

    if sample_size == 0:
        st.info("No posts match the current filters.")
    else:
        known_df = filtered_df[filtered_df["cause_category"] != "Unknown"]
        unknown_df = filtered_df[filtered_df["cause_category"] == "Unknown"]
        
        known_count = min(sample_size, len(known_df))
        unknown_count = sample_size - known_count
        
        sampled_known = known_df.sample(n=known_count)
        sampled_unknown = unknown_df.sample(n=unknown_count) if unknown_count > 0 else pd.DataFrame()
        
        sample_df = pd.concat([sampled_known, sampled_unknown]).sample(frac=1).reset_index(drop=True)
        
        col_left, col_right = st.columns(2)

        for index, (_, row) in enumerate(sample_df.iterrows()):
            platform = str(row.get("platform", "Unknown"))
            cause = str(row.get("cause_category", "Unknown"))
            title = str(row.get("post_title", ""))
            text = str(row.get("text_content", ""))
            
            emoji = platform_emojis.get(platform, "💬")
            target_col = col_left if index % 2 == 0 else col_right
            
            with target_col:
                with st.container(border=True):
                    head_col1, head_col2 = st.columns([1, 1])
                    with head_col1:
                        st.markdown(f"**{emoji} {platform}**")
                    with head_col2:
                        if cause == "Unknown":
                            st.markdown(f"<div style='background-color:#e2e8f0; color:#475569; padding:4px 8px; border-radius:6px; font-size:0.85em; text-align:center; font-weight:600;'>🤷 {cause}</div>", unsafe_allow_html=True)
                        else:
                            st.success(f"🎯 **{cause}**") 
                    
                    if pd.notna(title) and title.strip() and title.lower() != "nan":
                        short_title = title if len(title) < 150 else title[:147] + "..."
                        st.markdown(f"<div style='font-size: 0.85em; color: #64748b; margin-bottom: 8px;'><b>Main Post:</b> {short_title}</div>", unsafe_allow_html=True)
                    
                    st.markdown(f"> **{text}**")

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
        st.markdown(f"**Per-Class Breakdown ({best_overall['name']})**")
        
        # Parse classification report dynamically
        report_data = []
        for class_name in labels:
            if "report" in best_overall and class_name in best_overall["report"]:
                row_data = best_overall["report"][class_name]
                report_data.append({
                    "Category": class_name,
                    "Precision": row_data.get("precision", 0.0),
                    "Recall": row_data.get("recall", 0.0),
                    "F1-Score": row_data.get("f1-score", 0.0),
                    "Support": int(row_data.get("support", 0))
                })
        
        if report_data:
            df_report = pd.DataFrame(report_data)
            styled_report = df_report.style.format({
                "Precision": "{:.3f}", "Recall": "{:.3f}", "F1-Score": "{:.3f}"
            })
            st.dataframe(styled_report, use_container_width=True, hide_index=True)
        else:
            st.info("Classification report data not available.")

    st.markdown("---")

    # 2. COMPARISON SECTIONS
    view_selection = st.radio(
        "Select Comparison View",
        options=["Baseline Comparison (Random Forest)", "Deep Learning Comparison (XLM-RoBERTa)", "All Models Benchmark"],
        horizontal=True
    )

    if view_selection == "Baseline Comparison (Random Forest)":
        st.subheader("Baseline Family: Random Forest")
        st.caption("Default baseline vs. hyperparameter-tuned variants")
        
        render_metrics_comparison(rf_models)

        rf_with_cm = [m for m in rf_models if m.get("confusion_matrix") is not None]
        if rf_with_cm:
            st.markdown("---")
            st.markdown("#### 🎯 Interactive Confusion Matrix")
            selected_rf_cm = st.selectbox("Select RF Model to visualize:", options=[m["name"] for m in rf_with_cm])
            chosen_model = next(m for m in rf_with_cm if m["name"] == selected_rf_cm)
            
            render_confusion_matrix(chosen_model["confusion_matrix"], labels, title=f"{chosen_model['name']} Predictions")

    elif view_selection == "Deep Learning Comparison (XLM-RoBERTa)":
        st.subheader("Deep Learning Family: XLM-RoBERTa")
        st.caption("Comparing transformer hyperparameter configurations")
        
        render_metrics_comparison(dl_models)

        dl_with_cm = [m for m in dl_models if m.get("confusion_matrix") is not None]
        if dl_with_cm:
            st.markdown("---")
            st.markdown("#### 🎯 Interactive Confusion Matrix")
            selected_dl_cm = st.selectbox("Select Deep Learning Model to visualize:", options=[m["name"] for m in dl_with_cm])
            chosen_model = next(m for m in dl_with_cm if m["name"] == selected_dl_cm)
            
            render_confusion_matrix(chosen_model["confusion_matrix"], labels, title=f"{chosen_model['name']} Predictions")

    else:
        st.subheader("Overall Benchmark (Baseline vs. Deep Learning)")
        st.caption("Comparing all tested baseline and transformer setups.")
        render_metrics_comparison(all_models)
