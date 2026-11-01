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
import json
import os
import streamlit.components.v1 as components
from viz import class_table_html, confusion_matrix_html, metric_bars_html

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
        # Separate the known categories from the unknown ones
        known_df = filtered_df[filtered_df["cause_category"] != "Unknown"]
        unknown_df = filtered_df[filtered_df["cause_category"] == "Unknown"]
        
        # Figure out how many we can take from the 'known' pile
        known_count = min(sample_size, len(known_df))
        unknown_count = sample_size - known_count
        
        # Sample them accordingly
        sampled_known = known_df.sample(n=known_count)
        sampled_unknown = unknown_df.sample(n=unknown_count) if unknown_count > 0 else pd.DataFrame()
        
        # Combine and shuffle them so it looks like a natural feed
        sample_df = pd.concat([sampled_known, sampled_unknown]).sample(frac=1).reset_index(drop=True)
        
        # Create a 2-column grid for a masonry-style layout
        col_left, col_right = st.columns(2)

        for index, (_, row) in enumerate(sample_df.iterrows()):
            platform = str(row.get("platform", "Unknown"))
            cause = str(row.get("cause_category", "Unknown"))
            title = str(row.get("post_title", ""))
            text = str(row.get("text_content", ""))
            
            emoji = platform_emojis.get(platform, "💬")
            
            # Alternate placing cards into the left and right columns
            target_col = col_left if index % 2 == 0 else col_right
            
            with target_col:
                with st.container(border=True):
                    # Header row: Platform and Classification Badge
                    head_col1, head_col2 = st.columns([1, 1])
                    with head_col1:
                        st.markdown(f"**{emoji} {platform}**")
                    with head_col2:
                        # Make 'Unknown' tags grey instead of green so they stand out less
                        if cause == "Unknown":
                            st.markdown(f"<div style='background-color:#e2e8f0; color:#475569; padding:4px 8px; border-radius:6px; font-size:0.85em; text-align:center; font-weight:600;'>🤷 {cause}</div>", unsafe_allow_html=True)
                        else:
                            st.success(f"🎯 **{cause}**") 
                    
                    # Visually distinguish the Main Post (Context) from the Comment (Predicted Text)
                    if pd.notna(title) and title.strip() and title.lower() != "nan":
                        # Truncate overly long main posts so they don't dominate the card
                        short_title = title if len(title) < 150 else title[:147] + "..."
                        st.markdown(f"<div style='font-size: 0.85em; color: #64748b; margin-bottom: 8px;'><b>Main Post:</b> {short_title}</div>", unsafe_allow_html=True)
                    
                    # Highlight the actual text content the NLP model classified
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
        st.markdown("### Overall Benchmark (Baseline vs. Deep Learning)")
        st.caption("Comprehensive side-by-side comparison of all evaluated models across key metrics.")

        # 1. Prepare data for native Streamlit/Plotly components
        benchmark_records = []
        for m in all_models:
            metrics = m.get("metrics", {})
            benchmark_records.append({
                "Model Name": m.get("name", "Unknown"),
                "Family": m.get("family", "Unknown"),
                "Accuracy": metrics.get("Accuracy", 0.0),
                "F1 (Weighted)": metrics.get("F1 (Weighted)", 0.0),
                "F1 (Macro)": metrics.get("F1 (Macro)", 0.0),
                "Recall": metrics.get("Recall (Weighted)", 0.0),
            })
        
        df_benchmark = pd.DataFrame(benchmark_records)

        # 2. Tabular View (with color gradients for examiners to easily spot top performers)
        st.markdown("#### 🔢 Metrics Summary Table")
        
        # Apply a background gradient to the numeric columns
        metric_cols = ["Accuracy", "F1 (Weighted)", "F1 (Macro)", "Recall"]
        styled_df = df_benchmark.style.format({col: "{:.2f}%" for col in metric_cols}) \
                                      .background_gradient(subset=metric_cols, cmap="Blues")
        
        st.dataframe(styled_df, use_container_width=True, hide_index=True)

        # 3. Interactive Visual View (Grouped Bar Chart)
        st.markdown("#### 📊 Visual Comparison")
        
        # Melt dataframe to long format for Plotly Express
        df_melted = df_benchmark.melt(
            id_vars=["Model Name", "Family"],
            value_vars=metric_cols,
            var_name="Metric",
            value_name="Score (%)"
        )

        fig_bench = px.bar(
            df_melted, 
            x="Model Name", 
            y="Score (%)", 
            color="Metric", 
            barmode="group",
            text="Score (%)", # Display exact values on the bars
            hover_data=["Family"]
        )
        
        # Clean up the chart layout for presentations
        fig_bench.update_traces(texttemplate='%{text:.1f}', textposition='outside')
        fig_bench.update_layout(
            xaxis_title="",
            yaxis_title="Score (%)",
            legend_title="Evaluation Metric",
            legend=dict(
                orientation="h", 
                yanchor="bottom", 
                y=1.05, 
                xanchor="right", 
                x=1
            ),
            margin=dict(t=60) # Leave room for the legend
        )
        
        # Increase the y-axis range slightly so top numbers aren't cut off
        max_score = df_melted["Score (%)"].max()
        fig_bench.update_yaxes(range=[0, min(100, max_score + 10)])

        st.plotly_chart(fig_bench, use_container_width=True)
