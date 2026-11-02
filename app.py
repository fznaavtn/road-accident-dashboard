"""
Road Accident Cause Dashboard — Streamlit App
================================================
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import json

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
    h1, h2, h3 {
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
    # Make sure your data is here
    return pd.read_pickle("data/final_predictions.pkl") 

@st.cache_data
def load_model_data():
    with open("data/model_results.json", "r") as f:
        return json.load(f)

# Load Data
df = load_predictions()
model_data = load_model_data()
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
    # Make sure matplotlib is in requirements.txt for background_gradient to work!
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
# FLOATING TOP FILTERS (Using st.form for "Apply" button)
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
        
    # The submit button that triggers the filtering
    submitted = st.form_submit_button("Apply Filters")

# Apply filters (Executes on first load, and subsequently when button is clicked)
filtered_df = df[
    df["platform"].isin(platforms)
    & df["cause_category"].isin(cause_categories)
]


# =====================================================================
# TABS
# =====================================================================
tab_home, tab_model = st.tabs(["🏠 Home", "📊 Model Performance"])

# ---------------------------------------------------------------------
# TAB 1: HOME
# ---------------------------------------------------------------------
with tab_home:
    st.title("Road Accident Cause Insights")
    st.caption("Predicted causes of road accidents from Malaysian social media (X, Reddit, Facebook)")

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
    # VISUAL CARDS BLOCK FOR POSTS (Floating Carousel)
    # =====================================================================
    st.markdown("### 📝 Confirmed Accident Feed")
    st.caption("A live-scrolling carousel of confirmed road accident posts. (Hover your mouse over the cards to pause the scrolling).")

    platform_emojis = {"X": "🐦", "Twitter": "🐦", "Reddit": "🤖", "Facebook": "📘"}

    # 1. FILTER: Only include posts that are NOT classified as "Unknown"
    confirmed_df = filtered_df[filtered_df["cause_category"] != "Unknown"]
    sample_size = min(15, len(confirmed_df))

    if sample_size > 0:
        # Sample the data
        sample_df = confirmed_df.sample(n=sample_size).reset_index(drop=True)
        
        # 2. Build the HTML for the individual cards
        cards_html = ""
        for _, row in sample_df.iterrows():
            platform = str(row.get("platform", "Unknown"))
            cause = str(row.get("cause_category", "Unknown"))
            title = str(row.get("post_title", ""))
            text = str(row.get("text_content", ""))
            
            emoji = platform_emojis.get(platform, "💬")
            # Truncate title if too long
            short_title = title if len(title) < 90 else title[:87] + "..."
            
            cards_html += f"""
            <div class="carousel-card">
                <div class="card-header">
                    <span style="font-weight: 600; color: #0f172a;">{emoji} {platform}</span>
                    <span class="card-badge">🎯 {cause}</span>
                </div>
                <div class="card-title"><b>Main:</b> {short_title}</div>
                <div class="card-text">{text}</div>
            </div>
            """
            
        # 3. Wrap the cards inside a CSS-animated scrolling track
        # We duplicate {cards_html} twice to create a seamless infinite loop
        carousel_html = f"""
        <style>
            .carousel-container {{
                overflow: hidden;
                width: 100%;
                padding: 10px 0;
                position: relative;
                margin-top: 10px;
            }}
            .carousel-track {{
                display: flex;
                gap: 20px;
                width: max-content;
                /* Change '40s' to speed up or slow down the scrolling */
                animation: scrollCarousel 40s linear infinite;
            }}
            /* Pause the animation when the user hovers over the feed */
            .carousel-track:hover {{
                animation-play-state: paused;
            }}
            .carousel-card {{
                background: #ffffff;
                border: 1px solid #e2e8f0;
                border-radius: 12px;
                padding: 20px;
                width: 380px; /* Fixed width so they stay uniform */
                box-shadow: 0 4px 6px -1px rgba(0,0,0,0.05);
                flex-shrink: 0;
                display: flex;
                flex-direction: column;
                white-space: normal;
                transition: transform 0.2s;
            }}
            .carousel-card:hover {{
                transform: translateY(-4px);
                box-shadow: 0 10px 15px -3px rgba(0,0,0,0.1);
            }}
            .card-header {{
                display: flex;
                justify-content: space-between;
                align-items: center;
                margin-bottom: 12px;
            }}
            .card-badge {{
                background-color: #dcfce7;
                color: #166534;
                padding: 4px 10px;
                border-radius: 20px;
                font-size: 0.8em;
                font-weight: 700;
            }}
            .card-title {{
                font-size: 0.85em;
                color: #64748b;
                margin-bottom: 8px;
                line-height: 1.4;
            }}
            .card-text {{
                color: #334155;
                font-size: 0.9em;
                line-height: 1.6;
                /* Limits text to 4 lines and adds an ellipsis (...) */
                display: -webkit-box;
                -webkit-line-clamp: 4;
                -webkit-box-orient: vertical;
                overflow: hidden;
            }}
            /* The keyframes that make it move infinitely */
            @keyframes scrollCarousel {{
                0% {{ transform: translateX(0); }}
                100% {{ transform: translateX(calc(-50% - 10px)); }}
            }}
        </style>
        
        <div class="carousel-container">
            <div class="carousel-track">
                {cards_html}
                {cards_html}
            </div>
        </div>
        """
        
        # Render the custom HTML via Streamlit
        st.markdown(carousel_html, unsafe_allow_html=True)
        
    else:
        st.info("No confirmed accident posts available for the selected filters. (Only 'Unknown' causes exist).")

# ---------------------------------------------------------------------
# TAB 2: MODEL PERFORMANCE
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
                        "F1-Score": row_data.get("f1-score", 0.0),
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
        options=["Baseline Comparison", "Deep Learning Comparison", "All Models Benchmark"],
        default="Baseline Comparison"
    )

    if view_selection == "Baseline Comparison":
        st.subheader("Baseline Family: Random Forest")
        render_metrics_comparison(rf_models)
        rf_with_cm = [m for m in rf_models if m.get("confusion_matrix") is not None]
        if rf_with_cm:
            st.markdown("---")
            selected_rf_cm = st.selectbox("Select Model to view Confusion Matrix:", options=[m["name"] for m in rf_with_cm])
            chosen_model = next(m for m in rf_with_cm if m["name"] == selected_rf_cm)
            render_confusion_matrix(chosen_model["confusion_matrix"], labels, title=f"{chosen_model['name']} Predictions")

    elif view_selection == "Deep Learning Comparison":
        st.subheader("Deep Learning Family: XLM-RoBERTa")
        render_metrics_comparison(dl_models)
        dl_with_cm = [m for m in dl_models if m.get("confusion_matrix") is not None]
        if dl_with_cm:
            st.markdown("---")
            selected_dl_cm = st.selectbox("Select Model to view Confusion Matrix:", options=[m["name"] for m in dl_with_cm])
            chosen_model = next(m for m in dl_with_cm if m["name"] == selected_dl_cm)
            render_confusion_matrix(chosen_model["confusion_matrix"], labels, title=f"{chosen_model['name']} Predictions")

    else:
        st.subheader("Overall Benchmark (Baseline vs. Deep Learning)")
        render_metrics_comparison(all_models)
