import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import plotly.express as px
import numpy as np
import json
import html
from pathlib import Path

# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Road Accident Cause Dashboard",
    page_icon="🚧",
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"], [class*="st-"] {
    font-family: 'Plus Jakarta Sans', sans-serif !important;
}

.stApp {
    background-color: #f8fafc;
}

h1, h2, h3, h4 {
    color: #0f172a !important;
    font-weight: 700 !important;
}

[data-testid="stMetric"] {
    background: white;
    border: 1px solid #e2e8f0;
    padding: 18px 10px;
    border-radius: 12px;
    box-shadow: 0 2px 6px rgba(0,0,0,0.04);
}

[data-testid="stMetricLabel"] {
    font-weight: 600 !important;
    color: #64748b !important;
}

[data-testid="stMetricValue"] {
    font-weight: 800 !important;
    color: #0f172a !important;
    font-size: 1.4rem !important;
}

[data-testid="stForm"] {
    background: linear-gradient(145deg, #ffffff, #f8fafc);
    border: 1px solid #e2e8f0;
    border-top: 4px solid #2563eb;
    padding: 24px;
    border-radius: 16px;
    margin-bottom: 24px;
}

[data-testid="stFormSubmitButton"] button {
    background: #2563eb !important;
    color: white !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
}

.stTabs [data-baseweb="tab"] {
    background: #f1f5f9;
    border-radius: 8px 8px 0 0;
    padding: 12px 20px;
    font-weight: 600;
}

.stTabs [aria-selected="true"] {
    background: white;
    color: #2563eb !important;
    border-bottom: 3px solid #2563eb !important;
}
</style>
""", unsafe_allow_html=True)

# ============================================================
# DATA LOADING
# ============================================================

@st.cache_data
def load_predictions():
    return pd.read_pickle(DATA_DIR / "final_predictions.pkl")


@st.cache_data
def load_model_data():
    with open(
        DATA_DIR / "model_results.json",
        "r",
        encoding="utf-8"
    ) as file:
        return json.load(file)


@st.cache_data
def load_feature_data():

    filenames = {
        "tfidf": "top_tfidf_terms_per_class.csv",
        "keywords": "top_keywords_per_class.csv",
        "platform_counts": "class_counts_by_platform.csv",
        "class_counts": "class_counts.csv"
    }

    result = {}

    for key, filename in filenames.items():
        path = DATA_DIR / filename

        if path.exists():
            result[key] = pd.read_csv(path)
        else:
            result[key] = pd.DataFrame()

    return result

@st.cache_data
def load_normalization_data():
    path = DATA_DIR / "normalization_comparison.xlsx"
    if path.exists():
        return pd.read_excel(path)
    return None

try:
    df = load_predictions()
    model_data = load_model_data()
except Exception as e:
    st.error(f"Unable to load dashboard data: {e}")
    st.stop()

feature_data = load_feature_data()
df_norm = load_normalization_data()

labels = model_data["labels"]
all_models = model_data["models"]

rf_models = [
    m for m in all_models
    if m["family"] == "Random Forest"
]

xlmr_models = [
    m for m in all_models
    if m["family"] == "XLM-RoBERTa"
]

best_overall = max(
    all_models,
    key=lambda m: m["metrics"]["Accuracy"]
)

# ============================================================
# HELPER FUNCTIONS
# ============================================================

def show_comparison(models):

    if not models:
        st.warning("No model results available.")
        return

    rows = []

    for model in models:

        metrics = model["metrics"]

        rows.append({
            "Model": model["name"],
            "Accuracy": metrics["Accuracy"],
            "Precision": metrics["Precision (Weighted)"],
            "Recall": metrics["Recall (Weighted)"],
            "Macro-F1": metrics["F1 (Macro)"],
            "Weighted-F1": metrics["F1 (Weighted)"]
        })

    comparison_df = pd.DataFrame(rows)

    st.markdown("#### 🔢 Performance Metrics")

    metric_cols = [
        "Accuracy",
        "Precision",
        "Recall",
        "Macro-F1",
        "Weighted-F1"
    ]

    styled = (
        comparison_df.style
        .format({col: "{:.2f}%" for col in metric_cols})
        .background_gradient(
            subset=metric_cols,
            cmap="Blues"
        )
    )

    st.dataframe(
        styled,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("#### 📊 Performance Comparison")

    melted = comparison_df.melt(
        id_vars=["Model"],
        value_vars=metric_cols,
        var_name="Metric",
        value_name="Score"
    )

    fig = px.bar(
        melted,
        x="Model",
        y="Score",
        color="Metric",
        barmode="group",
        text="Score",
        template="plotly_white",
        color_discrete_sequence=px.colors.qualitative.Prism
    )

    fig.update_traces(
        texttemplate="%{text:.1f}",
        textposition="outside"
    )

    fig.update_layout(
        height=520,
        xaxis_title="",
        yaxis_title="Score (%)",
        legend=dict(
            orientation="h",
            y=1.12
        ),
        margin=dict(
            t=90,
            b=90,
            l=30,
            r=20
        )
    )

    fig.update_yaxes(range=[0, 105])

    st.plotly_chart(
        fig,
        use_container_width=True
    )


def show_confusion_matrix(model):

    cm = np.array(model["confusion_matrix"])

    fig = px.imshow(
        cm,
        x=labels,
        y=labels,
        text_auto=True,
        color_continuous_scale="Blues",
        labels={
            "x": "Predicted Cause",
            "y": "Actual Cause",
            "color": "Count"
        },
        aspect="auto"
    )

    fig.update_layout(
        title=model["name"],
        height=480,
        margin=dict(
            t=65,
            l=20,
            r=20,
            b=20
        )
    )

    fig.update_xaxes(tickangle=45)

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    correct = int(np.trace(cm))
    total = int(cm.sum())

    st.caption(
        f"Correct: {correct:,} | "
        f"Incorrect: {total - correct:,} | "
        f"Total: {total:,}"
    )


def show_classification_report(model):

    rows = []

    for label in labels:

        item = model["report"][label]

        rows.append({
            "Cause Category": label,
            "Precision": item["precision"],
            "Recall": item["recall"],
            "F1-Score": item["f1"],
            "Support": item["support"]
        })

    report_df = pd.DataFrame(rows)

    styled = (
        report_df.style
        .format({
            "Precision": "{:.3f}",
            "Recall": "{:.3f}",
            "F1-Score": "{:.3f}"
        })
        .background_gradient(
            subset=["Precision", "Recall", "F1-Score"],
            cmap="Greens"
        )
    )

    st.dataframe(
        styled,
        use_container_width=True,
        hide_index=True
    )


def get_xlmr_model(preprocessing, learning_rate):

    lr_token = (
        "5e5" if learning_rate == "5e-05"
        else "3e5"
    )

    matches = [
        m for m in xlmr_models
        if m.get("preprocessing") == preprocessing
        and lr_token in m["id"]
    ]

    return matches[0] if matches else None


def show_preprocessing_difference(
    manglish_model,
    no_manglish_model
):

    if not manglish_model or not no_manglish_model:
        st.warning("Missing model results for comparison.")
        return

    metrics = [
        ("Accuracy", "Accuracy"),
        ("F1 (Weighted)", "Weighted-F1"),
        ("F1 (Macro)", "Macro-F1")
    ]

    cols = st.columns(3)

    for col, (key, title) in zip(cols, metrics):

        manglish_score = manglish_model["metrics"][key]
        no_manglish_score = no_manglish_model["metrics"][key]

        difference = manglish_score - no_manglish_score

        col.metric(
            title,
            f"{manglish_score:.2f}%",
            f"{difference:+.2f} pp"
        )

    st.caption(
        "Values show Manglish performance and the difference "
        "relative to No Manglish. Positive values favour Manglish."
    )


def show_feature_table(data, title, cmap="Blues"):

    st.markdown(f"#### {title}")

    if data.empty:
        st.info("Feature data is not available.")
        return

    numeric_cols = data.select_dtypes(
        include="number"
    ).columns.tolist()

    styled = data.style

    if numeric_cols:
        styled = styled.background_gradient(
            subset=numeric_cols,
            cmap=cmap
        )

    st.dataframe(
        styled,
        use_container_width=True,
        hide_index=True,
        height=380
    )


# ============================================================
# DASHBOARD FILTERS
# ============================================================

st.markdown("### 🎛️ Dashboard Controls")

with st.form("dashboard_filters"):

    st.markdown("#### 🎯 Dashboard Filters")

    col1, col2 = st.columns(2)

    with col1:

        platform_options = sorted(
            df["platform"].dropna().unique().tolist()
        )

        selected_platforms = st.multiselect(
            "📱 Filter by Platform",
            options=platform_options,
            default=platform_options
        )

    with col2:

        category_options = sorted(
            df["cause_category"].dropna().unique().tolist()
        )

        selected_categories = st.multiselect(
            "⚠️ Filter by Cause Category",
            options=category_options,
            default=category_options
        )

    st.form_submit_button("Apply Filters")

filtered_df = df[
    df["platform"].isin(selected_platforms)
    & df["cause_category"].isin(selected_categories)
].copy()

# ============================================================
# MAIN TABS
# ============================================================

tab_home, tab_features, tab_models = st.tabs([
    "🏠 Home",
    "🔍 Textual Features & Data",
    "📊 Model Performance"
])

# ============================================================
# TAB 1: HOME
# ============================================================

with tab_home:

    st.title("Road Accident Cause Insights")

    st.caption(
        "Classification of road accident causes from "
        "Malaysian social media platforms: X, Reddit and Facebook."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Posts Analyzed",
        f"{len(filtered_df):,}"
    )

    col2.metric(
        "Platforms Covered",
        filtered_df["platform"].nunique()
    )

    top_cause = (
        filtered_df["cause_category"].mode().iloc[0]
        if not filtered_df.empty
        else "N/A"
    )

    col3.metric(
        "Top Cause",
        top_cause
    )

    st.markdown("---")

    chart_col1, chart_col2 = st.columns([1.5, 1])

    with chart_col1:

        st.markdown("#### Cause Category Distribution")

        if not filtered_df.empty:

            counts = (
                filtered_df["cause_category"]
                .value_counts()
                .reset_index()
            )

            counts.columns = ["Cause Category", "Count"]

            fig = px.bar(
                counts,
                x="Count",
                y="Cause Category",
                color="Cause Category",
                text="Count",
                orientation="h",
                template="plotly_white",
                color_discrete_sequence=px.colors.qualitative.Pastel
            )

            fig.update_layout(
                showlegend=False,
                yaxis={
                    "categoryorder": "total ascending"
                }
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:
            st.info("No posts match the selected filters.")

    with chart_col2:

        st.markdown("#### Platform Share")

        if not filtered_df.empty:

            platform_counts = (
                filtered_df["platform"]
                .value_counts()
                .reset_index()
            )

            platform_counts.columns = ["Platform", "Count"]

            fig = px.pie(
                platform_counts,
                names="Platform",
                values="Count",
                hole=0.5,
                color_discrete_sequence=px.colors.qualitative.Set2
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    # --------------------------------------------------------
    # RANDOM SAMPLE POSTS
    # --------------------------------------------------------

    st.markdown("### 📝 Random Sample Post")

    st.caption(
        "A scrolling selection of road accident posts. "
        "Hover over the cards to pause."
    )

    confirmed_df = filtered_df[
        filtered_df["cause_category"] != "Unknown"
    ]

    sample_size = min(15, len(confirmed_df))

    if sample_size > 0:

        sample_df = confirmed_df.sample(
            n=sample_size,
            random_state=42
        )

        emojis = {
            "X": "🐦",
            "Twitter": "🐦",
            "Reddit": "🤖",
            "Facebook": "📘"
        }

        cards_html = ""

        for _, row in sample_df.iterrows():

            platform = str(row.get("platform", "Unknown"))
            cause = str(row.get("cause_category", "Unknown"))
            title = str(row.get("post_title", ""))
            content = str(row.get("text_content", ""))

            emoji = emojis.get(platform, "💬")

            cards_html += f"""
            <div class="post-card">
                <div class="post-header">
                    <b>{emoji} {html.escape(platform)}</b>
                    <span class="badge">
                        {html.escape(cause)}
                    </span>
                </div>

                <div class="post-title">
                    {html.escape(title[:90])}
                </div>

                <div class="post-content">
                    {html.escape(content[:350])}
                </div>
            </div>
            """

        carousel_html = f"""
        <html>
        <head>
        <style>
        body {{
            margin: 0;
            font-family: Arial, sans-serif;
        }}

        .carousel {{
            overflow: hidden;
            width: 100%;
            padding: 10px 0;
        }}

        .track {{
            display: flex;
            gap: 20px;
            width: max-content;
            animation: scroll 45s linear infinite;
        }}

        .track:hover {{
            animation-play-state: paused;
        }}

        .post-card {{
            background: white;
            border: 1px solid #e2e8f0;
            border-radius: 12px;
            padding: 20px;
            width: 360px;
            flex-shrink: 0;
            box-shadow: 0 3px 8px rgba(0,0,0,0.06);
        }}

        .post-header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 12px;
        }}

        .badge {{
            background: #dcfce7;
            color: #166534;
            padding: 5px 10px;
            border-radius: 20px;
            font-size: 12px;
            font-weight: bold;
        }}

        .post-title {{
            font-weight: bold;
            color: #475569;
            margin-bottom: 10px;
        }}

        .post-content {{
            color: #334155;
            line-height: 1.5;
            font-size: 14px;
        }}

        @keyframes scroll {{
            from {{ transform: translateX(0); }}
            to {{ transform: translateX(calc(-50% - 10px)); }}
        }}
        </style>
        </head>

        <body>
            <div class="carousel">
                <div class="track">
                    {cards_html}
                    {cards_html}
                </div>
            </div>
        </body>
        </html>
        """

        components.html(
            carousel_html,
            height=280,
            scrolling=False
        )

    else:
        st.info("No confirmed accident posts available.")

# ============================================================
# TAB 2: TEXTUAL FEATURES & DATA
# ============================================================

with tab_features:

    st.title("Dataset & Textual Features")

    st.caption(
        "Objectives 1 and 2: Text preprocessing, "
        "feature extraction and dataset analysis."
    )

    st.markdown("#### 🛠️ Preprocessing Impact (Objective 2)")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Records Changed by Normalization",
            "68.25%",
            "11,022 of 16,150 records",
            delta_color="normal"
        )
    with col2:
        st.metric(
            "Records Unchanged",
            "31.75%",
            "5,128 of 16,150 records",
            delta_color="off"
        )

    st.caption(
        "Demonstrates the percentage of social media posts that required Manglish "
        "handling and standardization prior to model training."
    )
    
    st.markdown("#### 🔄 Manglish Normalization Examples (Before & After)")
    st.caption("Genuine transformations from the dataset demonstrating abbreviation expansion, colloquial Malay normalization, and standardization of accident-related terminology.")

    if df_norm is not None and not df_norm.empty:
        changed_df = df_norm[df_norm['normalization_changed'] == True]
        display_df = changed_df[['cleaned_text', 'normalized_text']].rename(columns={
            'cleaned_text': 'Before Normalization (Manglish)',
            'normalized_text': 'After Normalization (Standardized)'
        })
        
        st.dataframe(display_df.head(8), use_container_width=True, hide_index=True)
        
        with st.expander("View More Examples"):
            st.dataframe(display_df.iloc[8:108], use_container_width=True, hide_index=True)
            
    else:
        # Verified fallback examples
        example_data = [
            {"Before Normalization (Manglish)": "takdan", "After Normalization (Standardized)": "tidak sempat"},
            {"Before Normalization (Manglish)": "apsal", "After Normalization (Standardized)": "kenapa"},
            {"Before Normalization (Manglish)": "moto yg msuk simpang", "After Normalization (Standardized)": "motosikal yang masuk simpang"},
            {"Before Normalization (Manglish)": "terkjut", "After Normalization (Standardized)": "terkejut"},
            {"Before Normalization (Manglish)": "sebb tu nk niaga", "After Normalization (Standardized)": "sebab tu hendak niaga"},
            {"Before Normalization (Manglish)": "sini mmg bahaya", "After Normalization (Standardized)": "sini memang bahaya"},
            {"Before Normalization (Manglish)": "bawak kereta langgar", "After Normalization (Standardized)": "bawa kereta melanggar"},
            {"Before Normalization (Manglish)": "jln", "After Normalization (Standardized)": "jalan"}
        ]
        st.dataframe(pd.DataFrame(example_data), use_container_width=True, hide_index=True)
        st.info("💡 Place 'normalization_comparison.xlsx' in your data folder to load the full interactive table.")

    st.markdown("---")

    st.markdown("### 📊 Dataset Distribution Overview")

    col1, col2 = st.columns(2)

    with col1:
        show_feature_table(
            feature_data["platform_counts"],
            "📱 Class Counts by Platform"
        )

    with col2:
        show_feature_table(
            feature_data["class_counts"],
            "🏷️ Overall Class Counts"
        )

    st.markdown("---")

    st.markdown(
        "### 🔠 Extracted Textual Features (Manglish Content)"
    )
    
    st.info("""
    **🧠 Linking Terms to Accident Causes (Objective 1):**
    * **Human Factors:** High-frequency terms indicate behavioral actions, such as *mabuk* (drunk), *laju* (fast), and *langgar lampu merah* (running red lights).
    * **Vehicle Factors:** Extraction successfully surfaced mechanical issues like *brek* (brakes) and *tayar pecah* (burst tires).
    * **Road/Environmental Factors:** Terminology effectively captures external hazards, including *hujan lebat* (heavy rain), *licin* (slippery), and *jalan berlubang* (potholes).
    """)

    col1, col2 = st.columns(2)

    with col1:
        show_feature_table(
            feature_data["keywords"],
            "🔑 Top Keywords per Class",
            "Greens"
        )

    with col2:
        show_feature_table(
            feature_data["tfidf"],
            "📈 Top TF-IDF Terms per Class",
            "Greens"
        )

# ============================================================
# TAB 3: MODEL PERFORMANCE
# ============================================================

with tab_models:

    st.title("Model Performance & Comparison")

    # --------------------------------------------------------
    # BEST MODEL
    # --------------------------------------------------------

    st.subheader("🏆 Best Performing Model Overall")

    with st.container(border=True):

        col1, col2 = st.columns([1, 2])

        with col1:

            st.markdown(f"### {best_overall['name']}")

            st.caption(
                f"Family: {best_overall['family']} | "
                f"Preprocessing: "
                f"{best_overall.get('preprocessing', 'N/A')}"
            )

            m1, m2 = st.columns(2)

            m1.metric(
                "Accuracy",
                f"{best_overall['metrics']['Accuracy']:.2f}%"
            )

            m2.metric(
                "Weighted-F1",
                f"{best_overall['metrics']['F1 (Weighted)']:.2f}%"
            )

            m3, m4 = st.columns(2)

            m3.metric(
                "Macro-F1",
                f"{best_overall['metrics']['F1 (Macro)']:.2f}%"
            )

            m4.metric(
                "Recall",
                f"{best_overall['metrics']['Recall (Weighted)']:.2f}%"
            )

        with col2:

            st.markdown("#### Per-Class Breakdown")

            show_classification_report(best_overall)

    st.caption(
        "Best-performing model is selected by test accuracy. "
        "Macro-F1 should also be considered because the "
        "dataset contains imbalanced classes."
    )

    st.markdown("---")

    # --------------------------------------------------------
    # MODEL COMPARISON SELECTOR
    # --------------------------------------------------------

    comparison_view = st.radio(
        "Select Comparison View",
        [
            "Random Forest Comparison",
            "Manglish vs No Manglish",
            "Deep Learning Comparison",
            "All Models Benchmark"
        ],
        horizontal=True
    )

    st.markdown("---")

    # ========================================================
    # RANDOM FOREST COMPARISON
    # ========================================================

    if comparison_view == "Random Forest Comparison":

        st.subheader(
            "🌲 Random Forest: Baseline and Tuned Models"
        )

        show_comparison(rf_models)

        st.markdown("#### Confusion Matrix")

        selected_rf = st.selectbox(
            "Select Random Forest Model",
            [m["name"] for m in rf_models]
        )

        chosen_rf = next(
            m for m in rf_models
            if m["name"] == selected_rf
        )

        show_confusion_matrix(chosen_rf)

        st.markdown("#### Classification Report")

        show_classification_report(chosen_rf)

        if "hyperparameters" in chosen_rf:

            st.markdown("#### Hyperparameters")

            st.json(chosen_rf["hyperparameters"])

    # ========================================================
    # MANGLISH VS NO MANGLISH
    # ========================================================

    elif comparison_view == "Manglish vs No Manglish":

        st.subheader(
            "🛠️ Manglish Normalization Impact"
        )
        
        st.info("""
        **Evaluating Manglish Preprocessing (Objective 2 Results):**
        * **Overall Performance:** Manglish normalization yielded a slight increase in overall classification accuracy for both models (+0.09 pp for XLM-RoBERTa 5e-05, and +0.22 pp for Random Forest).
        * **Metric Sensitivity (Macro-F1):** The No Manglish model retained a higher Macro-F1 score for XLM-R. This highlights the sensitivity to severe class imbalance. Specifically, the **Road/Environmental Factors** class only contains **23 test records**. Because Accuracy and Weighted-F1 are heavily influenced by the majority classes (Human Factors and Unknown), evaluating the Macro-F1 metric is essential for seeing how minority classes are affected by normalization.
        """)

        st.caption(
            "Comparing the same model configurations "
            "with and without Manglish normalization."
        )

        model_family = st.radio(
            "Choose Model Family",
            ["Random Forest", "XLM-RoBERTa"],
            horizontal=True
        )

        # ----------------------------------------------------
        # RANDOM FOREST NORMALIZATION COMPARISON
        # ----------------------------------------------------

        if model_family == "Random Forest":

            tuned_models = [
                m for m in rf_models
                if "Tuned" in m["name"]
            ]

            show_comparison(tuned_models)

            manglish_rf = next(
                (
                    m for m in tuned_models
                    if m.get("preprocessing") == "Manglish"
                ),
                None
            )

            no_manglish_rf = next(
                (
                    m for m in tuned_models
                    if m.get("preprocessing") == "No Manglish"
                ),
                None
            )

            st.markdown("#### Performance Difference")

            show_preprocessing_difference(
                manglish_rf,
                no_manglish_rf
            )

            selected_rf = st.selectbox(
                "Select Confusion Matrix",
                [m["name"] for m in tuned_models]
            )

            chosen_rf = next(
                m for m in tuned_models
                if m["name"] == selected_rf
            )

            show_confusion_matrix(chosen_rf)

        # ----------------------------------------------------
        # XLM-R NORMALIZATION COMPARISON
        # ----------------------------------------------------

        else:

            st.markdown(
                "### XLM-RoBERTa: Manglish vs No Manglish"
            )

            learning_rate = st.selectbox(
                "Select Learning Rate",
                ["5e-05", "3e-05"]
            )

            manglish_model = get_xlmr_model(
                "Manglish",
                learning_rate
            )

            no_manglish_model = get_xlmr_model(
                "No Manglish",
                learning_rate
            )

            selected_models = [
                m for m in [
                    manglish_model,
                    no_manglish_model
                ]
                if m is not None
            ]

            show_comparison(selected_models)

            st.markdown("#### Performance Difference")

            show_preprocessing_difference(
                manglish_model,
                no_manglish_model
            )

            st.markdown("#### Confusion Matrix Comparison")

            col1, col2 = st.columns(2)

            with col1:

                st.markdown("**With Manglish Normalization**")

                if manglish_model:
                    show_confusion_matrix(manglish_model)

            with col2:

                st.markdown("**Without Manglish Normalization**")

                if no_manglish_model:
                    show_confusion_matrix(no_manglish_model)

            st.markdown("#### Classification Reports")

            col1, col2 = st.columns(2)

            with col1:

                st.markdown("**Manglish**")

                if manglish_model:
                    show_classification_report(manglish_model)

            with col2:

                st.markdown("**No Manglish**")

                if no_manglish_model:
                    show_classification_report(no_manglish_model)

    # ========================================================
    # DEEP LEARNING COMPARISON
    # ========================================================

    elif comparison_view == "Deep Learning Comparison":

        st.subheader(
            "🧠 XLM-RoBERTa Hyperparameter Comparison"
        )

        st.caption(
            "Four XLM-RoBERTa experiments: "
            "learning rates 3e-05 and 5e-05, "
            "with and without Manglish normalization."
        )

        show_comparison(xlmr_models)

        # ----------------------------------------------------
        # HYPERPARAMETER TABLE
        # ----------------------------------------------------

        st.markdown("#### ⚙️ Hyperparameter Settings")

        hyperparameter_rows = []

        for model in xlmr_models:

            learning_rate = (
                "5e-05" if "5e5" in model["id"]
                else "3e-05"
            )

            hyperparameter_rows.append({
                "Model": model["name"],
                "Preprocessing": model.get(
                    "preprocessing",
                    "N/A"
                ),
                "Learning Rate": learning_rate,
                "Epochs": 6,
                "Batch Size": 16,
                "Gradient Accumulation": 8,
                "Effective Batch Size": 128
            })

        st.dataframe(
            pd.DataFrame(hyperparameter_rows),
            use_container_width=True,
            hide_index=True
        )

        # ----------------------------------------------------
        # LEARNING RATE COMPARISON
        # ----------------------------------------------------

        st.markdown(
            "#### 📈 Manglish vs No Manglish by Learning Rate"
        )

        for learning_rate in ["3e-05", "5e-05"]:

            st.markdown(
                f"**Learning Rate: {learning_rate}**"
            )

            manglish_model = get_xlmr_model(
                "Manglish",
                learning_rate
            )

            no_manglish_model = get_xlmr_model(
                "No Manglish",
                learning_rate
            )

            show_preprocessing_difference(
                manglish_model,
                no_manglish_model
            )

        st.markdown("---")

        # ----------------------------------------------------
        # CONFUSION MATRICES
        # ----------------------------------------------------

        st.markdown("### 🔍 Confusion Matrices")

        preprocessing_choice = st.radio(
            "Select Preprocessing",
            ["Manglish", "No Manglish"],
            horizontal=True,
            key="xlmr_preprocessing"
        )

        model_3e5 = get_xlmr_model(
            preprocessing_choice,
            "3e-05"
        )

        model_5e5 = get_xlmr_model(
            preprocessing_choice,
            "5e-05"
        )

        col1, col2 = st.columns(2)

        with col1:

            st.markdown("#### Learning Rate: 3e-05")

            if model_3e5:
                show_confusion_matrix(model_3e5)

        with col2:

            st.markdown("#### Learning Rate: 5e-05")

            if model_5e5:
                show_confusion_matrix(model_5e5)

        # ----------------------------------------------------
        # CLASSIFICATION REPORT
        # ----------------------------------------------------

        st.markdown("### 📋 Classification Report")

        selected_xlmr = st.selectbox(
            "Select XLM-RoBERTa Model",
            [m["name"] for m in xlmr_models]
        )

        chosen_xlmr = next(
            m for m in xlmr_models
            if m["name"] == selected_xlmr
        )

        show_classification_report(chosen_xlmr)

        # ----------------------------------------------------
        # RESULTS INTERPRETATION
        # ----------------------------------------------------

        st.markdown("### 📌 Model Comparison Findings")

        st.info(
            "XLM-RoBERTa with Manglish normalization at "
            "learning rate 5e-05 achieved 95.91% accuracy "
            "and 95.90% Weighted-F1. "
            "It slightly outperformed the corresponding "
            "No Manglish model in these metrics. "
            "However, the No Manglish model achieved "
            "higher Macro-F1, indicating stronger "
            "class-balanced performance."
        )

    # ========================================================
    # ALL MODELS BENCHMARK
    # ========================================================

    else:

        st.subheader(
            "🏆 Overall Benchmark: Random Forest vs XLM-RoBERTa"
        )

        show_comparison(all_models)

        st.markdown("#### Best Model by Evaluation Metric")

        metric_names = [
            "Accuracy",
            "Precision (Weighted)",
            "Recall (Weighted)",
            "F1 (Macro)",
            "F1 (Weighted)"
        ]

        best_rows = []

        for metric in metric_names:

            winner = max(
                all_models,
                key=lambda m: m["metrics"][metric]
            )

            best_rows.append({
                "Metric": metric,
                "Best Model": winner["name"],
                "Score (%)": winner["metrics"][metric]
            })

        st.dataframe(
            pd.DataFrame(best_rows).style.format({
                "Score (%)": "{:.2f}%"
            }),
            use_container_width=True,
            hide_index=True
        )

        st.markdown("#### Model Confusion Matrix")

        selected_model = st.selectbox(
            "Select Model",
            [m["name"] for m in all_models]
        )

        chosen_model = next(
            m for m in all_models
            if m["name"] == selected_model
        )

        show_confusion_matrix(chosen_model)

        st.markdown("#### Per-Class Performance")

        show_classification_report(chosen_model)
