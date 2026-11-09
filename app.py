
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import json
import html
from pathlib import Path

# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Road Accident Cause Classification",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

COLORS = {
    "Human Factors": "#2563eb",
    "Road/Environmental Factors": "#0d9488",
    "Unknown": "#94a3b8",
    "Vehicle Factors": "#f59e0b"
}

# ============================================================
# 2. CUSTOM STYLING
# ============================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="st-"] {
    font-family: 'Plus Jakarta Sans', sans-serif !important;
}

.stApp {
    background: #f7f9fc;
}

.block-container {
    max-width: 1450px;
    padding-top: 1.5rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    color: #14243b !important;
    font-weight: 750 !important;
}

[data-testid="stMetric"] {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 14px;
    padding: 18px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.03);
    min-width: 0;
}

[data-testid="stMetricLabel"] {
    color: #64748b !important;
    font-size: 0.82rem !important;
    font-weight: 600 !important;
}

[data-testid="stMetricValue"] {
    font-size: 1.45rem !important;
    font-weight: 800 !important;
    color: #14243b !important;
}

[data-testid="stMetricDelta"] {
    font-size: 0.8rem !important;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    border-bottom: 1px solid #e2e8f0;
}

.stTabs [data-baseweb="tab"] {
    background: #eef2f7;
    border-radius: 9px 9px 0 0;
    padding: 12px 17px;
    font-weight: 650;
}

.stTabs [aria-selected="true"] {
    background: #ffffff;
    color: #2563eb !important;
    border-bottom: 3px solid #2563eb;
}

[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 14px !important;
}

.hero {
    background: linear-gradient(115deg, #14243b, #28548c);
    border-radius: 18px;
    padding: 30px 35px;
    margin-bottom: 24px;
    color: white;
}

.hero h1 {
    color: white !important;
    margin: 8px 0;
    font-size: 2rem;
}

.hero p {
    color: #dbeafe;
    line-height: 1.65;
    margin: 0;
}

.hero-label {
    color: #bfdbfe;
    font-size: 0.75rem;
    letter-spacing: 0.15em;
    font-weight: 800;
}

.section-caption {
    color: #64748b;
    font-size: 0.9rem;
}

.insight {
    background: #eff6ff;
    border-left: 4px solid #2563eb;
    padding: 15px 18px;
    border-radius: 8px;
    color: #334155;
    line-height: 1.65;
    margin: 12px 0;
}

div[data-testid="stDataFrame"] {
    border-radius: 10px;
    overflow: hidden;
}

</style>
""", unsafe_allow_html=True)

# ============================================================
# 3. DATA LOADING
# ============================================================

@st.cache_data
def load_predictions():
    return pd.read_pickle(
        DATA_DIR / "final_predictions.pkl"
    )


@st.cache_data
def load_models():
    with open(
        DATA_DIR / "model_results.json",
        encoding="utf-8"
    ) as f:
        return json.load(f)


@st.cache_data
def load_features():

    files = {
        "tfidf": "top_tfidf_terms_per_class.csv",
        "keywords": "top_keywords_per_class.csv",
        "platform_counts": "class_counts_by_platform.csv",
        "class_counts": "class_counts.csv"
    }

    output = {}

    for key, filename in files.items():

        path = DATA_DIR / filename

        output[key] = (
            pd.read_csv(path)
            if path.exists()
            else pd.DataFrame()
        )

    return output


@st.cache_data
def load_normalization():

    path = DATA_DIR / "normalization_comparison.xlsx"

    if path.exists():
        return pd.read_excel(path)

    return pd.DataFrame()


try:
    df = load_predictions()
    model_data = load_models()

except Exception as e:
    st.error(f"Error loading required data: {e}")
    st.stop()

feature_data = load_features()
norm_df = load_normalization()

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
# 4. HELPER FUNCTIONS
# ============================================================

def show_feature_table(data, title):

    st.markdown(f"#### {title}")

    if data.empty:
        st.info("Feature data is unavailable.")
        return

    st.dataframe(
        data,
        use_container_width=True,
        hide_index=True,
        height=340
    )


def get_xlmr_model(preprocessing, learning_rate):

    token = (
        "5e5" if learning_rate == "5e-05"
        else "3e5"
    )

    return next(
        (
            m for m in xlmr_models
            if m.get("preprocessing") == preprocessing
            and token in str(m.get("id", ""))
        ),
        None
    )


def get_rf_model(preprocessing, tuned=True):

    return next(
        (
            m for m in rf_models
            if m.get("preprocessing") == preprocessing
            and ("Tuned" in m["name"]) == tuned
        ),
        None
    )


def comparison_table(models):

    if not models:
        st.warning("No models available.")
        return

    rows = []

    for m in models:

        x = m["metrics"]

        rows.append({
            "Model": m["name"],
            "Accuracy": x["Accuracy"],
            "Weighted-F1": x["F1 (Weighted)"],
            "Macro-F1": x["F1 (Macro)"],
            "Precision": x["Precision (Weighted)"],
            "Recall": x["Recall (Weighted)"]
        })

    result = pd.DataFrame(rows)

    numeric = [
        "Accuracy",
        "Weighted-F1",
        "Macro-F1",
        "Precision",
        "Recall"
    ]

    styled = (
        result.style
        .format({c: "{:.2f}%" for c in numeric})
        .background_gradient(
            subset=[
                "Accuracy",
                "Weighted-F1",
                "Macro-F1"
            ],
            cmap="Blues"
        )
    )

    st.dataframe(
        styled,
        use_container_width=True,
        hide_index=True
    )


def performance_chart(models):

    if not models:
        return

    rows = []

    metric_names = {
        "Accuracy": "Accuracy",
        "F1 (Weighted)": "Weighted-F1",
        "F1 (Macro)": "Macro-F1"
    }

    for m in models:

        for key, display in metric_names.items():

            rows.append({
                "Model": m["name"],
                "Metric": display,
                "Score": m["metrics"][key]
            })

    chart_df = pd.DataFrame(rows)

    fig = px.bar(
        chart_df,
        x="Score",
        y="Model",
        color="Metric",
        orientation="h",
        barmode="group",
        text="Score",
        template="plotly_white",
        color_discrete_map={
            "Accuracy": "#2563eb",
            "Weighted-F1": "#0d9488",
            "Macro-F1": "#8b5cf6"
        }
    )

    fig.update_traces(
        texttemplate="%{text:.2f}%",
        textposition="outside",
        cliponaxis=False
    )

    fig.update_layout(
        height=max(360, len(models) * 105),
        xaxis_title="Score (%)",
        yaxis_title="",
        legend=dict(
            orientation="h",
            y=1.13
        ),
        margin=dict(
            t=55,
            b=25,
            l=10,
            r=75
        ),
        font=dict(
            family="Plus Jakarta Sans"
        )
    )

    fig.update_xaxes(range=[0, 108])
    fig.update_yaxes(autorange="reversed")

    st.plotly_chart(
        fig,
        use_container_width=True
    )


def confusion_matrix(model):

    cm = np.array(model["confusion_matrix"])

    short_labels = [
        "Human",
        "Road / Env.",
        "Unknown",
        "Vehicle"
    ] if len(labels) == 4 else labels

    fig = px.imshow(
        cm,
        x=short_labels,
        y=short_labels,
        text_auto=True,
        color_continuous_scale="Blues",
        labels={
            "x": "Predicted Category",
            "y": "Actual Category",
            "color": "Count"
        },
        aspect="auto"
    )

    fig.update_layout(
        height=430,
        margin=dict(
            t=35,
            l=20,
            r=20,
            b=30
        )
    )

    fig.update_yaxes(autorange="reversed")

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


def classification_report(model):

    rows = []

    for label in labels:

        r = model["report"][label]

        rows.append({
            "Cause Category": label,
            "Precision": r["precision"],
            "Recall": r["recall"],
            "F1-Score": r["f1"],
            "Support": r["support"]
        })

    result = pd.DataFrame(rows)

    styled = (
        result.style
        .format({
            "Precision": "{:.3f}",
            "Recall": "{:.3f}",
            "F1-Score": "{:.3f}"
        })
        .background_gradient(
            subset=["F1-Score"],
            cmap="Blues"
        )
    )

    st.dataframe(
        styled,
        use_container_width=True,
        hide_index=True
    )


def show_model_details(models, key):

    if not models:
        return

    selected = st.selectbox(
        "Select model for detailed evaluation",
        models,
        format_func=lambda m: m["name"],
        key=key
    )

    left, right = st.columns(
        [1.15, 1],
        gap="large"
    )

    with left:
        st.markdown("#### Confusion Matrix")
        confusion_matrix(selected)

    with right:
        st.markdown("#### Classification Report")
        classification_report(selected)

    if "hyperparameters" in selected:

        with st.expander("View Hyperparameters"):
            st.json(selected["hyperparameters"])


def normalization_difference(manglish, no_manglish):

    if not manglish or not no_manglish:
        st.warning("Matching model results not found.")
        return

    cols = st.columns(3)

    metrics = [
        ("Accuracy", "Accuracy"),
        ("F1 (Weighted)", "Weighted-F1"),
        ("F1 (Macro)", "Macro-F1")
    ]

    for col, (key, name) in zip(cols, metrics):

        difference = (
            manglish["metrics"][key]
            - no_manglish["metrics"][key]
        )

        col.metric(
            name,
            f"{manglish['metrics'][key]:.2f}%",
            f"{difference:+.2f} pp"
        )

    st.caption(
        "Values show Manglish results. "
        "Deltas are relative to No Manglish. "
        "Positive values favour Manglish."
    )


# ============================================================
# 5. DASHBOARD HEADER
# ============================================================

st.markdown("""
<div class="hero">
    <div class="hero-label">
        CSP650 · FINAL YEAR PROJECT
    </div>

    <h1>Road Accident Cause Classification</h1>

    <p>
        Malaysian social media text analysis using
        Manglish-aware preprocessing, Random Forest
        and XLM-RoBERTa.
        Exploring textual features, normalization impact
        and accident cause classification performance.
    </p>
</div>
""", unsafe_allow_html=True)

# ============================================================
# 6. NAVIGATION
# ============================================================

tab_home, tab_obj1, tab_obj2, tab_obj3 = st.tabs([
    "🏠 Home",
    "01 · Textual Features",
    "02 · Manglish Preprocessing",
    "03 · Model Comparison"
])

# ============================================================
# TAB 1: HOME
# ============================================================

with tab_home:

    st.title("Research Overview")

    st.caption(
        "Road accident-related discussions from "
        "X (Twitter), Reddit and Facebook."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total Records",
        f"{len(df):,}"
    )

    c2.metric(
        "Social Media Platforms",
        df["platform"].nunique()
    )

    c3.metric(
        "Cause Categories",
        df["cause_category"].nunique()
    )

    c4.metric(
        "Models Evaluated",
        len(all_models)
    )

    st.markdown("### Research Objectives")

    with st.container(border=True):

        st.markdown(
            "**Objective 1 — Textual Feature Identification**"
        )

        st.write(
            "Identify relevant road accident-related textual "
            "features from X, Reddit and Facebook, focusing "
            "on Malaysian road safety content."
        )

    with st.container(border=True):

        st.markdown(
            "**Objective 2 — Manglish Preprocessing**"
        )

        st.write(
            "Develop a multilingual text preprocessing "
            "approach and evaluate its effect on "
            "Manglish social media classification accuracy."
        )

    with st.container(border=True):

        st.markdown(
            "**Objective 3 — Model Comparison**"
        )

        st.write(
            "Compare machine learning and deep learning "
            "models for classifying Malaysian road "
            "accident causes using preprocessed text."
        )

    st.markdown("### Dataset Distribution")

    platform_options = sorted(
        df["platform"].dropna().unique().tolist()
    )

    category_options = sorted(
        df["cause_category"].dropna().unique().tolist()
    )

    with st.expander("Filter dataset", expanded=False):

        f1, f2 = st.columns(2)

        with f1:

            selected_platforms = st.multiselect(
                "Platform",
                platform_options,
                default=platform_options
            )

        with f2:

            selected_categories = st.multiselect(
                "Cause Category",
                category_options,
                default=category_options
            )

    filtered_df = df[
        df["platform"].isin(selected_platforms)
        & df["cause_category"].isin(selected_categories)
    ]

    left, right = st.columns(
        [1.3, 1],
        gap="large"
    )

    with left:

        st.markdown("#### Accident Cause Distribution")

        counts = (
            filtered_df["cause_category"]
            .value_counts()
            .rename_axis("Cause")
            .reset_index(name="Count")
        )

        if not counts.empty:

            fig = px.bar(
                counts,
                x="Count",
                y="Cause",
                color="Cause",
                text="Count",
                orientation="h",
                color_discrete_map=COLORS,
                template="plotly_white"
            )

            fig.update_layout(
                showlegend=False,
                height=370,
                xaxis_title="Number of Records",
                yaxis_title=""
            )

            fig.update_yaxes(autorange="reversed")

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:
            st.info("No matching records.")

    with right:

        st.markdown("#### Platform Distribution")

        counts = (
            filtered_df["platform"]
            .value_counts()
            .rename_axis("Platform")
            .reset_index(name="Count")
        )

        if not counts.empty:

            fig = px.pie(
                counts,
                names="Platform",
                values="Count",
                hole=0.58,
                color_discrete_sequence=[
                    "#2563eb",
                    "#0d9488",
                    "#8b5cf6"
                ]
            )

            fig.update_layout(height=370)

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    st.markdown("### Example Social Media Posts")

    st.caption(
        "Examples are taken from the dataset. "
        "Displayed cause categories are stored labels."
    )

    sample = filtered_df[
        filtered_df["cause_category"] != "Unknown"
    ].sample(
        n=min(
            5,
            len(
                filtered_df[
                    filtered_df["cause_category"] != "Unknown"
                ]
            )
        ),
        random_state=42
    )

    if sample.empty:

        st.info("No sample posts available.")

    else:

        for _, row in sample.iterrows():

            with st.container(border=True):

                platform = str(
                    row.get("platform", "Unknown")
                )

                cause = str(
                    row.get("cause_category", "Unknown")
                )

                st.markdown(
                    f"**{html.escape(platform)}** · "
                    f"{html.escape(cause)}"
                )

                title = row.get("post_title", "")

                if pd.notna(title) and str(title).strip():
                    st.markdown(
                        f"**{html.escape(str(title)[:130])}**"
                    )

                content = row.get("text_content", "")

                if pd.notna(content):
                    st.write(str(content)[:400])

# ============================================================
# TAB 2: OBJECTIVE 1
# ============================================================

with tab_obj1:

    st.title("Objective 1: Textual Feature Identification")

    st.caption(
        "Identify road accident-related textual features "
        "from Malaysian social media content."
    )

    st.markdown("### Dataset Characteristics")

    a, b = st.columns(2)

    with a:

        show_feature_table(
            feature_data["platform_counts"],
            "Class Counts by Platform"
        )

    with b:

        show_feature_table(
            feature_data["class_counts"],
            "Overall Class Counts"
        )

    st.divider()

    st.markdown("### Extracted Textual Features")

    a, b = st.columns(2)

    with a:

        show_feature_table(
            feature_data["keywords"],
            "Top Keywords per Class"
        )

    with b:

        show_feature_table(
            feature_data["tfidf"],
            "Top TF-IDF Terms per Class"
        )

    st.markdown("### Objective 1 Interpretation")

    st.info(
        "The extracted keywords and TF-IDF terms help "
        "identify textual patterns associated with "
        "different accident cause categories. "
        "Interpret the displayed features alongside "
        "their corresponding class labels."
    )

# ============================================================
# TAB 3: OBJECTIVE 2
# ============================================================

with tab_obj2:

    st.title("Objective 2: Manglish Preprocessing")

    st.caption(
        "Demonstrate the multilingual normalization "
        "approach and evaluate its effect on classification."
    )

    # --------------------------------------------------------
    # NORMALIZATION STATISTICS
    # --------------------------------------------------------

    st.markdown("### 1. Normalization Impact")

    required_columns = {
        "cleaned_text",
        "normalized_text"
    }

    if (
        not norm_df.empty
        and required_columns.issubset(norm_df.columns)
    ):

        before = (
            norm_df["cleaned_text"]
            .fillna("")
            .astype(str)
        )

        after = (
            norm_df["normalized_text"]
            .fillna("")
            .astype(str)
        )

        changed_mask = before != after

        total = len(norm_df)
        changed = int(changed_mask.sum())
        unchanged = total - changed

        changed_pct = (
            changed / total * 100
            if total else 0
        )

        unchanged_pct = (
            unchanged / total * 100
            if total else 0
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Total Records",
            f"{total:,}"
        )

        c2.metric(
            "Records Changed",
            f"{changed_pct:.2f}%",
            delta=f"{changed:,} records",
            delta_color="off"
        )

        c3.metric(
            "Records Unchanged",
            f"{unchanged_pct:.2f}%",
            delta=f"{unchanged:,} records",
            delta_color="off"
        )

        summary = pd.DataFrame({
            "Status": ["Changed", "Unchanged"],
            "Records": [changed, unchanged]
        })

        fig = px.pie(
            summary,
            names="Status",
            values="Records",
            hole=0.65,
            color="Status",
            color_discrete_map={
                "Changed": "#2563eb",
                "Unchanged": "#cbd5e1"
            }
        )

        fig.update_layout(
            height=320,
            margin=dict(
                t=10,
                b=10,
                l=10,
                r=10
            )
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.caption(
            "Changed records are those where cleaned_text "
            "and normalized_text differ. This measures "
            "normalization coverage, not normalization "
            "accuracy or classification accuracy."
        )

        # ----------------------------------------------------
        # BEFORE / AFTER TABLE
        # ----------------------------------------------------

        st.markdown(
            "### 2. Manglish Normalization Examples"
        )

        st.caption(
            "Actual before-and-after text pairs "
            "from normalization_comparison.xlsx."
        )

        changed_df = norm_df.loc[
            changed_mask,
            ["cleaned_text", "normalized_text"]
        ].copy()

        changed_df.columns = [
            "Before Normalization",
            "After Normalization"
        ]

        # Remove exact duplicates for a cleaner display
        changed_df = changed_df.drop_duplicates()

        search_term = st.text_input(
            "Search normalization examples",
            placeholder="Search for a word or phrase..."
        )

        if search_term.strip():

            mask = (
                changed_df["Before Normalization"]
                .astype(str)
                .str.contains(
                    search_term,
                    case=False,
                    regex=False,
                    na=False
                )
                |
                changed_df["After Normalization"]
                .astype(str)
                .str.contains(
                    search_term,
                    case=False,
                    regex=False,
                    na=False
                )
            )

            changed_df = changed_df.loc[mask]

        st.dataframe(
            changed_df.head(10),
            use_container_width=True,
            hide_index=True,
            height=380
        )

        with st.expander("View more normalization examples"):

            st.dataframe(
                changed_df.head(200),
                use_container_width=True,
                hide_index=True,
                height=420
            )

        st.caption(
            "These examples demonstrate text changes. "
            "Manual review is still needed to confirm "
            "that each transformation preserves meaning."
        )

    else:

        st.warning(
            "normalization_comparison.xlsx is missing "
            "or does not contain cleaned_text and "
            "normalized_text."
        )

    st.divider()

    # --------------------------------------------------------
    # MODEL COMPARISON
    # --------------------------------------------------------

    st.markdown(
        "### 3. Does Manglish Normalization Improve Performance?"
    )

    st.caption(
        "Compare the same model configuration "
        "with and without Manglish normalization."
    )

    family = st.radio(
        "Select Model Family",
        ["XLM-RoBERTa", "Random Forest"],
        horizontal=True,
        key="obj2_family"
    )

    if family == "XLM-RoBERTa":

        lr = st.selectbox(
            "Learning Rate",
            ["5e-05", "3e-05"],
            key="obj2_lr"
        )

        manglish_model = get_xlmr_model(
            "Manglish",
            lr
        )

        no_manglish_model = get_xlmr_model(
            "No Manglish",
            lr
        )

    else:

        rf_type = st.selectbox(
            "Random Forest Configuration",
            ["Tuned", "Baseline"],
            key="obj2_rf"
        )

        tuned = rf_type == "Tuned"

        manglish_model = get_rf_model(
            "Manglish",
            tuned
        )

        no_manglish_model = get_rf_model(
            "No Manglish",
            tuned
        )

    selected_models = [
        m for m in [
            manglish_model,
            no_manglish_model
        ]
        if m is not None
    ]

    comparison_table(selected_models)

    st.markdown("#### Performance Differences")

    normalization_difference(
        manglish_model,
        no_manglish_model
    )

    if len(selected_models) == 2:

        st.markdown("#### Visual Comparison")

        performance_chart(selected_models)

        show_model_details(
            selected_models,
            "obj2_details"
        )

        macro_difference = (
            manglish_model["metrics"]["F1 (Macro)"]
            - no_manglish_model["metrics"]["F1 (Macro)"]
        )

        accuracy_difference = (
            manglish_model["metrics"]["Accuracy"]
            - no_manglish_model["metrics"]["Accuracy"]
        )

        st.markdown("### Objective 2 Findings")

        st.info(
            f"For this configuration, Manglish normalization "
            f"changed accuracy by "
            f"{accuracy_difference:+.2f} percentage points "
            f"and Macro-F1 by "
            f"{macro_difference:+.2f} percentage points "
            f"relative to the No Manglish pipeline. "
            f"The effect varies by evaluation metric."
        )

# ============================================================
# TAB 4: OBJECTIVE 3
# ============================================================

with tab_obj3:

    st.title("Objective 3: Machine Learning vs Deep Learning")

    st.caption(
        "Compare Random Forest and XLM-RoBERTa "
        "using Manglish-preprocessed social media text."
    )

    # --------------------------------------------------------
    # BEST MODEL SUMMARY
    # --------------------------------------------------------

    st.markdown("### Best Performing Model Overall")

    st.markdown(
        f"#### {best_overall['name']}"
    )

    st.caption(
        f"Family: {best_overall['family']} | "
        f"Preprocessing: "
        f"{best_overall.get('preprocessing', 'N/A')}"
    )

    metrics = best_overall["metrics"]

    # Full-width cards prevent truncated percentages
    m1, m2, m3, m4 = st.columns(4)

    m1.metric(
        "Accuracy",
        f"{metrics['Accuracy']:.2f}%"
    )

    m2.metric(
        "Weighted-F1",
        f"{metrics['F1 (Weighted)']:.2f}%"
    )

    m3.metric(
        "Macro-F1",
        f"{metrics['F1 (Macro)']:.2f}%"
    )

    m4.metric(
        "Weighted Recall",
        f"{metrics['Recall (Weighted)']:.2f}%"
    )

    st.caption(
        "Best overall model is selected by test accuracy. "
        "Macro-F1 is also important because the "
        "cause categories are imbalanced."
    )

    st.divider()

    # --------------------------------------------------------
    # FINAL RF VS XLM-R COMPARISON
    # --------------------------------------------------------

    st.markdown(
        "### 1. Final ML vs DL Comparison"
    )

    st.caption(
        "Primary Objective 3 comparison: "
        "both models use Manglish preprocessing."
    )

    rf_best = max(
        [
            m for m in rf_models
            if m.get("preprocessing") == "Manglish"
        ],
        key=lambda m: m["metrics"]["Accuracy"],
        default=None
    )

    xlmr_best = max(
        [
            m for m in xlmr_models
            if m.get("preprocessing") == "Manglish"
        ],
        key=lambda m: m["metrics"]["Accuracy"],
        default=None
    )

    final_models = [
        m for m in [
            rf_best,
            xlmr_best
        ]
        if m is not None
    ]

    if len(final_models) == 2:

        comparison_table(final_models)

        performance_chart(final_models)

        st.markdown("#### Model Evaluation Details")

        show_model_details(
            final_models,
            "obj3_final"
        )

        rf_accuracy = rf_best["metrics"]["Accuracy"]
        xlmr_accuracy = xlmr_best["metrics"]["Accuracy"]

        rf_macro = rf_best["metrics"]["F1 (Macro)"]
        xlmr_macro = xlmr_best["metrics"]["F1 (Macro)"]

        accuracy_winner = (
            "XLM-RoBERTa"
            if xlmr_accuracy > rf_accuracy
            else "Random Forest"
            if rf_accuracy > xlmr_accuracy
            else "Both models"
        )

        macro_winner = (
            "XLM-RoBERTa"
            if xlmr_macro > rf_macro
            else "Random Forest"
            if rf_macro > xlmr_macro
            else "Both models"
        )

        st.info(
            f"**Objective 3 Finding:** "
            f"{accuracy_winner} achieved the higher "
            f"test accuracy, while {macro_winner} "
            f"achieved the higher Macro-F1. "
            f"These metrics highlight different "
            f"aspects of classification performance."
        )

    else:

        st.warning(
            "Both Manglish model families are required "
            "for the final comparison."
        )

    st.divider()

    # --------------------------------------------------------
    # RANDOM FOREST EXPERIMENTS
    # --------------------------------------------------------

    st.markdown(
        "### 2. Random Forest: Baseline vs Tuned"
    )

    manglish_rf = [
        m for m in rf_models
        if m.get("preprocessing") == "Manglish"
    ]

    comparison_table(manglish_rf)

    if manglish_rf:

        performance_chart(manglish_rf)

        show_model_details(
            manglish_rf,
            "obj3_rf"
        )

    st.divider()

    # --------------------------------------------------------
    # XLM-R EXPERIMENTS
    # --------------------------------------------------------

    st.markdown(
        "### 3. XLM-RoBERTa: Learning Rate Comparison"
    )

    manglish_xlmr = [
        m for m in xlmr_models
        if m.get("preprocessing") == "Manglish"
    ]

    comparison_table(manglish_xlmr)

    if manglish_xlmr:

        performance_chart(manglish_xlmr)

        show_model_details(
            manglish_xlmr,
            "obj3_xlmr"
        )

    with st.expander("XLM-RoBERTa Training Configuration"):

        st.write(
            "Training settings used in the reported "
            "experiments:"
        )

        st.table(
            pd.DataFrame({
                "Parameter": [
                    "Epochs",
                    "Batch Size",
                    "Gradient Accumulation",
                    "Effective Batch Size",
                    "Learning Rates"
                ],
                "Value": [
                    "6",
                    "16",
                    "8",
                    "128",
                    "3e-05, 5e-05"
                ]
            })
        )

    st.divider()

    # --------------------------------------------------------
    # COMPLETE BENCHMARK
    # --------------------------------------------------------

    with st.expander(
        "Additional Analysis: All 8 Model Experiments"
    ):

        st.caption(
            "Includes Manglish and No Manglish results "
            "for completeness. The primary Objective 3 "
            "comparison is shown above."
        )

        comparison_table(all_models)

        performance_chart(all_models)

        show_model_details(
            all_models,
            "obj3_all"
        )

# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "CSP650 Final Year Project | "
    "Road Accident Cause Classification | "
    "Random Forest & XLM-RoBERTa"
)
