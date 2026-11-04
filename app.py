"""
Road Accident Cause Dashboard — Streamlit App
================================================
Three tabs: Home (Feed), Textual Features (Objectives 1 & 2), Model Performance (technical).
Floating top filters: Platform, Cause Category.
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

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif !important;
    }
    
    .filter-container {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        padding: 16px 20px;
        border-radius: 12px;
        margin-bottom: 24px;
    }
    
    .objective-box {
        background-color: #f0fdf4;
        border-left: 4px solid #22c55e;
        padding: 16px 20px;
        border-radius: 0 8px 8px 0;
        margin-bottom: 20px;
    }
</style>
""", unsafe_allow_html=True)

# =====================================================================
# DATA LOADING 
# =====================================================================
@st.cache_data
def load_predictions():
    return pd.read_csv("data/tokenized_stopped_dataset.xlsx") 

@st.cache_data
def load_model_data():
    with open("data/model_results.json", "r") as f:
        return json.load(f)

@st.cache_data
def load_feature_data():
    """
    Loads the new Excel files for Objectives 1 & 2.
    Make sure these exact filenames are inside your 'data/' folder.
    """
    try:
        df_tfidf = pd.read_excel("data/top_tfidf_terms_per_class.xlsx")
        df_keywords = pd.read_excel("data/top_Keywords_per_class.xlsx")
        df_platform_counts = pd.read_excel("data/class_counts_by_platform.xlsx")
        df_class_counts = pd.read_excel("data/class_counts.xlsx")
        return df_tfidf, df_keywords, df_platform_counts, df_class_counts
    except Exception as e:
        st.error(f"Error loading feature Excel files: {e}. Please ensure they are in the 'data/' folder and 'openpyxl' is installed.")
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

# Load Data
df = load_predictions()
model_data = load_model_data()
df_tfidf, df_keywords, df_platform_counts, df_class_counts = load_feature_data()

labels = model_data["labels"]
all_models = model_data["models"]
rf_models = [m for m in all_models if m["family"] == "Random Forest"]
dl_models = [m for m in all_models if m["family"] == "XLM-RoBERTa"]
best_overall = max(all_models, key=lambda x: x["metrics"]["Accuracy"])

# =====================================================================
# FLOATING TOP FILTERS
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

filtered_df = df[
    df["platform"].isin(platforms)
    & df["cause_category"].isin(cause_categories)
]

# =====================================================================
# TABS
# =====================================================================
tab_home, tab_features, tab_model = st.tabs(["🏠 Live Feed", "🔍 Textual Features & Data", "📊 Model Performance"])

# ---------------------------------------------------------------------
# TAB 1: HOME (FEED)
# ---------------------------------------------------------------------
with tab_home:
    st.title("Social Media Accident Insights")
    st.caption("Monitoring Malaysian road safety content on X, Reddit, and Facebook.")

    # RANDOMIZED FEED
    st.markdown("### 📝 Random Sample Feed")
    st.caption("A randomized look at the processed text data and model classifications. Change filters to pull a new batch.")

    sample_size = min(10, len(filtered_df))
    platform_emojis = {"X": "🐦", "Twitter": "🐦", "Reddit": "🤖", "Facebook": "📘"}

    if sample_size == 0:
        st.info("No posts match the current filters.")
    else:
        known_df = filtered_df[filtered_df["cause_category"] != "Unknown"]
        unknown_df = filtered_df[filtered_df["cause_category"] == "Unknown"]
        
        known_count = min(sample_size, len(known_df))
        unknown_count = sample_size - known_count
        
        sampled_known = known_df.sample(n=known_count) if known_count > 0 else pd.DataFrame()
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
# TAB 2: TEXTUAL FEATURES & DATA (NEW)
# ---------------------------------------------------------------------
with tab_features:
    st.title("Dataset & Textual Features")
    st.caption("Addressing Objectives 1 & 2: Feature extraction and Manglish text preprocessing.")
    
    # PROJECT OBJECTIVES BANNER
    st.markdown("""
    <div class="objective-box">
        <h4 style="margin-top: 0; color: #166534;">🎯 Project Objectives Achieved</h4>
        <ol style="color: #15803d; margin-bottom: 0;">
            <li><b>Identify relevant road accident-related textual features</b> from social media platforms including X (Twitter), Reddit, and Facebook, focusing on Malaysian road safety content.</li>
            <li><b>Develop a multilingual text preprocessing approach</b> to improve classification accuracy for Manglish social media content.</li>
        </ol>
    </div>
    """, unsafe_allow_html=True)

    # DATASET DISTRIBUTION
    st.markdown("### 📊 Dataset Distribution")
    dist_col1, dist_col2 = st.columns(2)
    
    with dist_col1:
        st.markdown("**Class Counts by Platform**")
        if not df_platform_counts.empty:
            st.dataframe(df_platform_counts, use_container_width=True)
            
    with dist_col2:
        st.markdown("**Overall Class Counts**")
        if not df_class_counts.empty:
            st.dataframe(df_class_counts, use_container_width=True)

    st.markdown("---")

    # TEXTUAL FEATURES (TF-IDF & Keywords)
    st.markdown("### 🔠 Extracted Textual Features (Manglish Content)")
    st.caption("These tables showcase the successful extraction of multilingual and Manglish features post-preprocessing.")
    
    feat_col1, feat_col2 = st.columns(2)
    
    with feat_col1:
        st.markdown("**Top Keywords per Class**")
        if not df_keywords.empty:
            st.dataframe(df_keywords, use_container_width=True, height=400)
            
    with feat_col2:
        st.markdown("**Top TF-IDF Terms per Class**")
        if not df_tfidf.empty:
            st.dataframe(df_tfidf, use_container_width=True, height=400)

# ---------------------------------------------------------------------
# TAB 3: MODEL PERFORMANCE (technical)
# ---------------------------------------------------------------------
with tab_model:
    st.title("Model Performance & Comparison")
    st.caption("Technical evaluation across Baseline (Random Forest) and Deep Learning (XLM-RoBERTa) models.")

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

    view_selection = st.radio(
        "Select Comparison View",
        options=["Baseline Comparison (Random Forest)", "Deep Learning Comparison (XLM-RoBERTa)", "All Models Benchmark"],
        horizontal=True
    )

    if view_selection == "Baseline Comparison (Random Forest)":
        st.markdown("### Baseline Family: Random Forest")
        bars_html, bars_h = metric_bars_html(rf_models, title="Random Forest Configuration Metrics", subtitle="Default baseline vs. hyperparameter-tuned variants")
        components.html(bars_html, height=bars_h)

        rf_with_cm = [m for m in rf_models if m.get("confusion_matrix") is not None]
        if rf_with_cm:
            st.markdown("#### Confusion Matrix")
            selected_rf_cm = st.selectbox("Select RF Model", options=[m["name"] for m in rf_with_cm])
            chosen_model = next(m for m in rf_with_cm if m["name"] == selected_rf_cm)
            cm_html, cm_h = confusion_matrix_html(chosen_model["confusion_matrix"], labels, title=f"Confusion Matrix: {chosen_model['name']}")
            components.html(cm_html, height=cm_h)

    elif view_selection == "Deep Learning Comparison (XLM-RoBERTa)":
        st.markdown("### Deep Learning Family: XLM-RoBERTa")
        bars_html, bars_h = metric_bars_html(dl_models, title="XLM-RoBERTa Tuning Comparison", subtitle="Comparing learning rates (LR 5e-05 vs LR 3e-05)")
        components.html(bars_html, height=bars_h)

        dl_with_cm = [m for m in dl_models if m.get("confusion_matrix") is not None]
        if dl_with_cm:
            st.markdown("#### Confusion Matrix")
            selected_dl_cm = st.selectbox("Select Deep Learning Model", options=[m["name"] for m in dl_with_cm])
            chosen_model = next(m for m in dl_with_cm if m["name"] == selected_dl_cm)
            cm_html, cm_h = confusion_matrix_html(chosen_model["confusion_matrix"], labels, title=f"Confusion Matrix: {chosen_model['name']}")
            components.html(cm_html, height=cm_h)

    else:
        st.markdown("### Overall Benchmark (Baseline vs. Deep Learning)")
        bars_html, bars_h = metric_bars_html(all_models, title="Full Model Benchmark", subtitle="Comparing all tested baseline and transformer setups")
        components.html(bars_html, height=bars_h)
