"""
Road Accident Cause Dashboard — Streamlit App
================================================
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
import streamlit.components.v1 as components

# =====================================================================
# PAGE CONFIG & CUSTOM MODERN TYPOGRAPHY
# =====================================================================
st.set_page_config(
    page_title="Road Accident Cause Dashboard",
    page_icon="🚧",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# 🎨 ADVANCED CUSTOM CSS FOR PREMIUM DASHBOARD LOOK
st.markdown("""
<style>
    /* Import modern Google Font */
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&display=swap');

    /* Apply font globally */
    html, body, [class*="css"], [class*="st-"] {
        font-family: 'Plus Jakarta Sans', sans-serif !important;
    }
    
    /* 🌟 Enhanced Filter Form Container */
    [data-testid="stForm"] {
        background: linear-gradient(145deg, #ffffff, #f8fafc);
        border: 1px solid #e2e8f0;
        border-top: 4px solid #2563eb; /* Blue accent line on top */
        padding: 24px 32px;
        border-radius: 16px;
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.05), 0 4px 6px -2px rgba(0, 0, 0, 0.025);
        margin-bottom: 32px;
    }

    /* Apply Button Styling */
    [data-testid="stFormSubmitButton"] button {
        background-color: #2563eb !important;
        color: white !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        border: none !important;
        padding: 2px 24px !important;
        transition: all 0.2s;
        float: right;
    }
    [data-testid="stFormSubmitButton"] button:hover {
        background-color: #1d4ed8 !important;
        box-shadow: 0 4px 6px -1px rgba(37, 99, 235, 0.3);
    }

    /* 🏷️ Prettier Multiselect Tags (Chips) */
    div[data-baseweb="select"] span[data-baseweb="tag"] {
        background-color: #dbeafe !important; /* Soft blue */
        color: #1e40af !important; /* Dark blue text */
        border-radius: 20px !important; /* Pill shape */
        padding: 2px 12px !important;
        font-weight: 600 !important;
        font-size: 0.85rem !important;
        border: 1px solid #bfdbfe !important;
    }
    
    /* Clear button inside the tag */
    div[data-baseweb="select"] span[data-baseweb="tag"] svg {
        fill: #1e40af !important; 
    }

    /* ⌨️ Multiselect Input Box Hover/Focus */
    div[data-baseweb="select"] > div {
        border-radius: 10px !important;
        border: 1px solid #cbd5e1 !important;
        transition: all 0.2s ease-in-out;
        background-color: #ffffff !important;
    }
    div[data-baseweb="select"] > div:focus-within {
        box-shadow: 0 0 0 2px #bfdbfe !important;
        border-color: #3b82f6 !important;
    }

    /* 📝 Filter Labels */
    .stMultiSelect label {
        font-weight: 600 !important;
        color: #334155 !important;
        font-size: 0.95rem !important;
        padding-bottom: 4px !important;
    }

    /* Style the Metric Cards */
    [data-testid="stMetric"] {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        padding: 16px 24px;
        border-radius: 12px;
        box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.1), 0 1px 2px 0 rgba(0, 0, 0, 0.06);
        transition: transform 0.2s ease-in-out;
    }
    [data-testid="stMetric"]:hover {
        transform: translateY(-2px);
    }
    
    /* Style Metric Labels and Values */
    [data-testid="stMetricLabel"] {
        font-weight: 600 !important;
        color: #64748b !important;
        font-size: 0.95rem !important;
    }
    [data-testid="stMetricValue"] {
        font-weight: 800 !important;
        color: #0f172a !important;
        font-size: 1.6rem !important;
    }

    /* Beautiful Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: #f8fafc;
        border-radius: 8px 8px 0px 0px;
        gap: 4px;
        padding-top: 10px;
        padding-bottom: 10px;
        font-weight: 600;
        color: #475569;
    }
    .stTabs [aria-selected="true"] {
        background-color: #ffffff;
        color: #2563eb !important;
        border-bottom: 3px solid #2563eb !important;
    }
    
    /* Subtle background for the whole app */
    .stApp {
        background-color: #f8fafc;
    }
    
    /* Make headers pop */
    h1, h2, h3, h4 {
        color: #0f172a !important;
        font-weight: 700 !important;
    }
</style>
""", unsafe_allow_html=True)

# =====================================================================
# DATA LOADING 
# =====================================================================
@st.cache_data
def load_predictions():
    # Load the main dataset
    return pd.read_pickle(BASE_DIR / "data" / "final_predictions.pkl") 

@st.cache_data
def load_model_data():
    with open(BASE_DIR / "data" / "model_results.json", "r", encoding="utf-8") as f:
        return json.load(f)

@st.cache_data
def load_feature_data():
    """
    Loads the feature CSV files for Objectives 1 & 2.
    """
    try:
        df_tfidf = pd.read_csv(BASE_DIR / "data" / "top_tfidf_terms_per_class.csv")
        df_keywords = pd.read_csv(BASE_DIR / "data" / "top_keywords_per_class.csv")
        df_platform_counts = pd.read_csv(BASE_DIR / "data" / "class_counts_by_platform.csv")
        df_class_counts = pd.read_csv(BASE_DIR / "data" / "class_counts.csv")
        return df_tfidf, df_keywords, df_platform_counts, df_class_counts
    except Exception as e:
        st.error(f"Error loading feature CSV files: {e}. Please ensure they are named exactly and placed in the 'data/' folder.")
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
# HELPER FUNCTIONS FOR VISUALIZATIONS
# =====================================================================
def render_metrics_comparison(model_list):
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
    
    st.markdown("#### 🔢 Metrics Summary")
    styled_df = df_metrics.style.format({col: "{:.2f}%" for col in metric_cols}).background_gradient(subset=metric_cols, cmap="Blues")
    st.dataframe(styled_df, use_container_width=True, hide_index=True)

    st.markdown("#### 📊 Visual Comparison")
    df_melted = df_metrics.melt(
        id_vars=["Model Name", "Family"], value_vars=metric_cols,
        var_name="Metric", value_name="Score (%)"
    )
    
    fig = px.bar(
        df_melted, x="Model Name", y="Score (%)", color="Metric", 
        barmode="group", text="Score (%)", hover_data=["Family"],
        template="plotly_white",
        color_discrete_sequence=px.colors.qualitative.Prism
    )
    fig.update_traces(texttemplate='%{text:.1f}', textposition='outside', marker_line_width=0)
    fig.update_layout(
        xaxis_title="", yaxis_title="Score (%)",
        legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="right", x=1),
        margin=dict(t=60, b=20, l=20, r=20),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)"
    )
    fig.update_yaxes(range=[0, min(100, df_melted["Score (%)"].max() + 15)], showgrid=True, gridcolor='#f1f5f9')
    st.plotly_chart(fig, use_container_width=True)

def render_confusion_matrix(cm_data, class_labels, title="Confusion Matrix"):
    fig = px.imshow(
        cm_data,
        labels=dict(x="Predicted Class", y="Actual Class", color="Count"),
        x=class_labels,
        y=class_labels,
        text_auto=True,
        color_continuous_scale="Blues",
        aspect="auto",
        template="plotly_white"
    )
    fig.update_layout(
        title=dict(text=title, font=dict(size=18, family="Plus Jakarta Sans")),
        xaxis_title="Predicted Class",
        yaxis_title="Actual Class",
        margin=dict(t=50, l=120, b=50, r=50),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)"
    )
    st.plotly_chart(fig, use_container_width=True)


# =====================================================================
# FLOATING TOP FILTERS
# =====================================================================
st.markdown("### 🎛️ Dashboard Controls")

with st.form("filter_form"):
    st.markdown("<h4 style='margin-top: 0px; margin-bottom: 16px; color: #0f172a; font-weight: 700;'>🎯 Dashboard Filters</h4>", unsafe_allow_html=True)
    
    f_col1, f_col2 = st.columns(2)
    
    with f_col1:
        platforms = st.multiselect(
            "📱 Filter by Platform",
            options=sorted(df["platform"].dropna().unique()),
            default=sorted(df["platform"].dropna().unique()),
        )
        
    with f_col2:
        cause_categories = st.multiselect(
            "⚠️ Filter by Cause Category",
            options=sorted(df["cause_category"].dropna().unique()),
            default=sorted(df["cause_category"].dropna().unique()),
        )
        
    submitted = st.form_submit_button("Apply Filters")

filtered_df = df[
    df["platform"].isin(platforms)
    & df["cause_category"].isin(cause_categories)
]


# =====================================================================
# TABS
# =====================================================================
tab_home, tab_features, tab_model = st.tabs(["🏠 Home", "🔍 Textual Features & Data", "📊 Model Performance"])

# ---------------------------------------------------------------------
# TAB 1: HOME
# ---------------------------------------------------------------------
with tab_home:
    st.title("Road Accident Cause Insights")
    st.caption("Road accident cause categories in Malaysian social media (X, Reddit, Facebook). The dataset contains category labels, not saved per-record XLM-R predictions.")

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Posts Analyzed", f"{len(filtered_df):,}")
    col2.metric("Platforms Covered", filtered_df["platform"].nunique())
    col3.metric("Top Cause", filtered_df["cause_category"].mode()[0] if not filtered_df.empty else "N/A")

    st.markdown("<br>", unsafe_allow_html=True)

    c_col1, c_col2 = st.columns([1.5, 1])
    
    with c_col1:
        st.markdown("#### Cause Category Distribution")
        if not filtered_df.empty:
            cause_counts = filtered_df["cause_category"].value_counts().reset_index()
            cause_counts.columns = ["Cause Category", "Count"]
            fig_cause = px.bar(
                cause_counts, x="Count", y="Cause Category",
                color="Cause Category", text="Count", orientation='h',
                template="plotly_white", color_discrete_sequence=px.colors.qualitative.Pastel
            )
            fig_cause.update_layout(showlegend=False, yaxis={'categoryorder':'total ascending'}, plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
            fig_cause.update_traces(marker_line_width=0)
            st.plotly_chart(fig_cause, use_container_width=True)
        else:
            st.info("No data available for the selected filters.")

    with c_col2:
        st.markdown("#### Platform Share")
        if not filtered_df.empty:
            platform_counts = filtered_df["platform"].value_counts().reset_index()
            platform_counts.columns = ["Platform", "Count"]
            fig_platform = px.pie(
                platform_counts, names="Platform", values="Count", hole=0.5,
                template="plotly_white", color_discrete_sequence=px.colors.qualitative.Set2
            )
            fig_platform.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", margin=dict(t=0, b=0, l=0, r=0))
            st.plotly_chart(fig_platform, use_container_width=True)
        else:
            st.info("No data available.")

    # =====================================================================
    # VISUAL CARDS BLOCK FOR POSTS (Using components.html to prevent text bleed)
    # =====================================================================
    st.markdown("### 📝 Random Sample Post")
    st.caption("A live-scrolling carousel of confirmed road accident posts. (Hover your mouse over the cards to pause the scrolling).")

    platform_emojis = {"X": "🐦", "Twitter": "🐦", "Reddit": "🤖", "Facebook": "📘"}

    confirmed_df = filtered_df[filtered_df["cause_category"] != "Unknown"]
    sample_size = min(15, len(confirmed_df))

    if sample_size > 0:
        sample_df = confirmed_df.sample(n=sample_size).reset_index(drop=True)
        
        cards_html = ""
        for _, row in sample_df.iterrows():
            platform = str(row.get("platform", "Unknown"))
            cause = str(row.get("cause_category", "Unknown"))
            title = str(row.get("post_title", ""))
            text = str(row.get("text_content", ""))
            
            emoji = platform_emojis.get(platform, "💬")
            short_title = title if len(title) < 90 else title[:87] + "..."
            
            # Clean up potential text issues replacing newlines
            safe_text = text.replace('\n', ' ').replace('"', '&quot;')
            safe_title = short_title.replace('\n', ' ').replace('"', '&quot;')
            
            cards_html += f"""
            <div class="carousel-card">
                <div class="card-header">
                    <span style="font-weight: 600; color: #0f172a;">{emoji} {platform}</span>
                    <span class="card-badge">🎯 {cause}</span>
                </div>
                <div class="card-title"><b>Main:</b> {safe_title}</div>
                <div class="card-text">{safe_text}</div>
            </div>
            """
            
        carousel_html = f"""
        <!DOCTYPE html>
        <html>
        <head>
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&display=swap');
            body {{
                font-family: 'Plus Jakarta Sans', sans-serif;
                margin: 0;
                padding: 0;
                background-color: transparent;
            }}
            .carousel-container {{ overflow: hidden; width: 100%; padding: 10px 0; position: relative; }}
            .carousel-track {{ display: flex; gap: 20px; width: max-content; animation: scrollCarousel 40s linear infinite; }}
            .carousel-track:hover {{ animation-play-state: paused; }}
            .carousel-card {{ 
                background: #ffffff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 20px; 
                width: 380px; box-shadow: 0 4px 6px -1px rgba(0,0,0,0.05); flex-shrink: 0; 
                display: flex; flex-direction: column; white-space: normal; transition: transform 0.2s; 
            }}
            .carousel-card:hover {{ transform: translateY(-4px); box-shadow: 0 10px 15px -3px rgba(0,0,0,0.1); }}
            .card-header {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px; }}
            .card-badge {{ background-color: #dcfce7; color: #166534; padding: 4px 10px; border-radius: 20px; font-size: 0.8em; font-weight: 700; }}
            .card-title {{ font-size: 0.85em; color: #64748b; margin-bottom: 8px; line-height: 1.4; }}
            .card-text {{ color: #334155; font-size: 0.9em; line-height: 1.6; display: -webkit-box; -webkit-line-clamp: 4; -webkit-box-orient: vertical; overflow: hidden; }}
            @keyframes scrollCarousel {{ 0% {{ transform: translateX(0); }} 100% {{ transform: translateX(calc(-50% - 10px)); }} }}
        </style>
        </head>
        <body>
            <div class="carousel-container">
                <div class="carousel-track">
                    {cards_html}
                    {cards_html}
                </div>
            </div>
        </body>
        </html>
        """
        
        # Use components.html to completely isolate the HTML from Streamlit's Markdown parser
        components.html(carousel_html, height=270, scrolling=False)
        
    else:
        st.info("No confirmed accident posts available for the selected filters. (Only 'Unknown' causes exist).")


# ---------------------------------------------------------------------
# TAB 2: TEXTUAL FEATURES & DATA
# ---------------------------------------------------------------------
with tab_features:
    st.title("Dataset & Textual Features")
    st.caption("Addressing Objectives 1 & 2: Feature extraction and Manglish text preprocessing.")
    
    st.markdown("<br>", unsafe_allow_html=True)

    # ==========================================
    # PREPROCESSING IMPACT HIGHLIGHT
    # ==========================================
    st.markdown("#### 🛠️ Preprocessing Impact")
    
    # Using columns to keep the metric card a nice, compact size
    impact_col1, impact_col2, impact_col3 = st.columns(3)
    
    with impact_col1:
        st.metric(
            label="Different Final Tokenized Records", 
            value="88.08%", 
            delta="14,225 of 16,150 rows",
            delta_color="normal"
        )
        
    st.caption("Difference between the final tokenized texts in both pipelines; not a causal measure of normalization alone.")

    st.markdown("<hr style='margin-top: 10px; margin-bottom: 30px; border-color: #e2e8f0;'>", unsafe_allow_html=True)

    # ==========================================
    # DATASET DISTRIBUTION CARDS (Blue Theme)
    # ==========================================
    st.markdown("#### 📊 Dataset Distribution Overview")
    dist_col1, dist_col2 = st.columns(2)
    
    with dist_col1:
        with st.container(border=True):
            st.markdown("<h5 style='color: #2563eb; margin-top: 0;'>📱 Class Counts by Platform</h5>", unsafe_allow_html=True)
            st.caption("Breakdown of accident categories across X, Reddit, and Facebook.")
            if not df_platform_counts.empty:
                numeric_cols = df_platform_counts.select_dtypes(include=['number']).columns
                styled_platform = df_platform_counts.style.background_gradient(subset=numeric_cols, cmap="Blues") if len(numeric_cols) > 0 else df_platform_counts
                st.dataframe(styled_platform, use_container_width=True, hide_index=True)
            else:
                st.info("No data available.")
            
    with dist_col2:
        with st.container(border=True):
            st.markdown("<h5 style='color: #2563eb; margin-top: 0;'>🏷️ Overall Class Counts</h5>", unsafe_allow_html=True)
            st.caption("Total volume of posts per accident category in the processed dataset.")
            if not df_class_counts.empty:
                numeric_cols = df_class_counts.select_dtypes(include=['number']).columns
                styled_class = df_class_counts.style.background_gradient(subset=numeric_cols, cmap="Blues") if len(numeric_cols) > 0 else df_class_counts
                st.dataframe(styled_class, use_container_width=True, hide_index=True)
            else:
                st.info("No data available.")

    st.markdown("<br>", unsafe_allow_html=True)

    # ==========================================
    # TEXTUAL FEATURES CARDS (Green Theme)
    # ==========================================
    st.markdown("#### 🔠 Extracted Textual Features (Manglish Content)")
    st.caption("Showcasing the successful extraction of multilingual and Manglish features post-preprocessing.")
    
    feat_col1, feat_col2 = st.columns(2)
    
    with feat_col1:
        with st.container(border=True):
            st.markdown("<h5 style='color: #16a34a; margin-top: 0;'>🔑 Top Keywords per Class</h5>", unsafe_allow_html=True)
            st.caption("Most frequent relevant words extracted after cleaning Manglish text.")
            if not df_keywords.empty:
                numeric_cols = df_keywords.select_dtypes(include=['number']).columns
                styled_kw = df_keywords.style.background_gradient(subset=numeric_cols, cmap="Greens") if len(numeric_cols) > 0 else df_keywords
                st.dataframe(styled_kw, use_container_width=True, hide_index=True, height=380)
            else:
                st.info("No data available.")
            
    with feat_col2:
        with st.container(border=True):
            st.markdown("<h5 style='color: #16a34a; margin-top: 0;'>📈 Top TF-IDF Terms per Class</h5>", unsafe_allow_html=True)
            st.caption("Terms with the highest statistical importance for each category.")
            if not df_tfidf.empty:
                numeric_cols = df_tfidf.select_dtypes(include=['number']).columns
                styled_tfidf = df_tfidf.style.background_gradient(subset=numeric_cols, cmap="Greens") if len(numeric_cols) > 0 else df_tfidf
                st.dataframe(styled_tfidf, use_container_width=True, hide_index=True, height=380)
            else:
                st.info("No data available.")



# ---------------------------------------------------------------------
# TAB 3: MODEL PERFORMANCE
# ---------------------------------------------------------------------
with tab_model:
    st.title("Model Performance & Comparison")
    
    st.subheader("🏆 Best Performing Model Overall")
    with st.container(border=True):
        winner_col1, winner_col2 = st.columns([1, 2])
        
        with winner_col1:
            st.markdown(f"<h3 style='color: #2563eb; margin-top:0;'>{best_overall['name']}</h3>", unsafe_allow_html=True)
            st.caption(f"Family: {best_overall['family']} | Tag: {best_overall.get('tag', 'N/A')}")
            st.markdown("<br>", unsafe_allow_html=True)
            
            m1, m2 = st.columns(2)
            m1.metric("Accuracy", f"{best_overall['metrics']['Accuracy']:.2f}%")
            m2.metric("Weighted F1", f"{best_overall['metrics']['F1 (Weighted)']:.2f}%")
            
            m3, m4 = st.columns(2)
            m3.metric("Macro F1", f"{best_overall['metrics']['F1 (Macro)']:.2f}%")
            m4.metric("Recall", f"{best_overall['metrics']['Recall (Weighted)']:.2f}%")

        with winner_col2:
            st.markdown(f"**Per-Class Breakdown**")
            report_data = []
            for class_name in labels:
                if "report" in best_overall and class_name in best_overall["report"]:
                    row_data = best_overall["report"][class_name]
                    report_data.append({
                        "Category": class_name,
                        "Precision": row_data.get("precision", 0.0),
                        "Recall": row_data.get("recall", 0.0),
                        "F1-Score": row_data.get("f1", row_data.get("f1-score", 0.0)),
                        "Support": int(row_data.get("support", 0))
                    })
            
            if report_data:
                df_report = pd.DataFrame(report_data)
                styled_report = df_report.style.format({
                    "Precision": "{:.3f}", "Recall": "{:.3f}", "F1-Score": "{:.3f}"
                }).background_gradient(cmap="Greens")
                st.dataframe(styled_report, use_container_width=True, hide_index=True)

    st.markdown("---")

    view_selection = st.pills(
        "Select Comparison View",
        options=["Random Forest Comparison", "Manglish vs No Manglish", "Deep Learning Comparison", "All Models Benchmark"],
        default="Random Forest Comparison"
    )

    if view_selection == "Random Forest Comparison":
        st.subheader("Random Forest: Baseline and Tuned Models")
        render_metrics_comparison(rf_models)
        rf_with_cm = [m for m in rf_models if m.get("confusion_matrix") is not None]
        if rf_with_cm:
            st.markdown("---")
            selected_rf_cm = st.selectbox("Select Model to view Confusion Matrix:", options=[m["name"] for m in rf_with_cm])
            chosen_model = next(m for m in rf_with_cm if m["name"] == selected_rf_cm)
            render_confusion_matrix(chosen_model["confusion_matrix"], labels, title=f"{chosen_model['name']} Predictions")

    elif view_selection == "Manglish vs No Manglish":
        st.subheader("Manglish Normalization Impact on Random Forest")
        st.caption("Same 16,150 aligned records; 12,920 training and 3,230 testing records. Results are from the held-out test set.")
        tuned_rf = [m for m in rf_models if "Tuned" in m["name"]]
        render_metrics_comparison(tuned_rf)

        if len(tuned_rf) == 2:
            manglish_rf = next((m for m in tuned_rf if "No Manglish" not in m["name"]), None)
            plain_rf = next((m for m in tuned_rf if "No Manglish" in m["name"]), None)
            if manglish_rf and plain_rf:
                st.markdown("#### Performance Difference (Manglish minus No Manglish)")
                a, b, c = st.columns(3)
                for col, key, label in [
                    (a, "Accuracy", "Accuracy"),
                    (b, "F1 (Weighted)", "Weighted F1"),
                    (c, "F1 (Macro)", "Macro F1"),
                ]:
                    delta = manglish_rf["metrics"][key] - plain_rf["metrics"][key]
                    col.metric(label, f"{manglish_rf['metrics'][key]:.2f}%", f"{delta:+.2f} percentage points")
                st.caption("These are small descriptive differences, not evidence of statistical significance.")

        rf_with_cm = [m for m in rf_models if m.get("confusion_matrix") is not None]
        selected_rf_cm = st.selectbox("Select Random Forest confusion matrix:",
                                      options=[m["name"] for m in rf_with_cm],
                                      key="manglish_cm_selection")
        chosen_model = next(m for m in rf_with_cm if m["name"] == selected_rf_cm)
        render_confusion_matrix(chosen_model["confusion_matrix"], labels,
                                title=f"{chosen_model['name']} Predictions")

    elif view_selection == "Deep Learning Comparison":
        st.subheader("Deep Learning Family: XLM-RoBERTa")
        render_metrics_comparison(dl_models)
        st.markdown("#### XLM-RoBERTa Hyperparameter Settings")
        st.caption("Both experiments: 6 epochs, per-device batch size 16, gradient accumulation 8 (effective batch size 128 per device).")
        st.dataframe(pd.DataFrame([
            {"Model": m["name"], "Learning rate": "5e-05" if m["id"] == "xlmr_5e5" else "3e-05",
             "Epochs": 6, "Batch size": 16, "Gradient accumulation": 8}
            for m in dl_models
        ]), use_container_width=True, hide_index=True)

        dl_with_cm = [m for m in dl_models if m.get("confusion_matrix") is not None]
        if dl_with_cm:
            st.markdown("---")
            st.markdown("#### Confusion Matrices — Side by Side")
            st.caption("Rows represent actual classes; columns represent predicted classes. Both matrices use the same 3,230 test records.")
            cm_cols = st.columns(2)
            for col, model in zip(cm_cols, sorted(dl_with_cm, key=lambda m: m["slot"], reverse=True)):
                with col:
                    render_confusion_matrix(model["confusion_matrix"], labels, title=model["name"])
                    cm = model["confusion_matrix"]
                    correct = sum(cm[i][i] for i in range(len(labels)))
                    total = sum(sum(row) for row in cm)
                    st.caption(f"Correct: {correct:,} | Incorrect: {total-correct:,} | Total: {total:,}")

            st.markdown("#### Per-Class Classification Report")
            selected_dl = st.selectbox("Choose XLM-R model", options=[m["name"] for m in dl_with_cm], key="xlmr_class_report")
            chosen_dl = next(m for m in dl_with_cm if m["name"] == selected_dl)
            report_rows = [
                {"Cause Category": label,
                 "Precision": chosen_dl["report"][label]["precision"],
                 "Recall": chosen_dl["report"][label]["recall"],
                 "F1-Score": chosen_dl["report"][label]["f1"],
                 "Support": chosen_dl["report"][label]["support"]}
                for label in labels
            ]
            st.dataframe(pd.DataFrame(report_rows).style.format({"Precision":"{:.2f}","Recall":"{:.2f}","F1-Score":"{:.2f}"}),
                         use_container_width=True, hide_index=True)
            st.info("LR 5e-05 has the highest overall accuracy and macro-F1 among the tested XLM-R configurations. The Road/Environmental class has only 23 test samples, so interpret its score cautiously.")

    else:
        st.subheader("Overall Benchmark (Baseline vs. Deep Learning)")
        render_metrics_comparison(all_models)
