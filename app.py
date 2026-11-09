
"""CSP650 Road Accident Cause Classification — examiner-friendly Streamlit dashboard.
Keep app.py beside data/model_results.json, data/final_predictions.pkl and feature CSVs.
"""
import html
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Road Accident Cause | FYP Dashboard",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="collapsed"
)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"

NAVY = "#14243b"
BLUE = "#2563eb"
TEAL = "#0d9488"

COLORS = {
    "Human Factors": "#2563eb",
    "Road/Environmental Factors": "#0d9488",
    "Unknown": "#94a3b8",
    "Vehicle Factors": "#f59e0b"
}

# ============================================================
# DASHBOARD STYLING
# ============================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="st-"], button, input {
    font-family: 'Plus Jakarta Sans', sans-serif !important;
}

.stApp {
    background: #f7f9fc;
}

.block-container {
    max-width: 1400px;
    padding-top: 1.5rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    color: #14243b !important;
    letter-spacing: -0.035em;
}

h1 {
    font-size: 2.05rem !important;
}

h2 {
    font-size: 1.4rem !important;
}

/* Metric cards */
[data-testid="stMetric"] {
    background: white;
    border: 1px solid #e4eaf2;
    border-radius: 16px;
    padding: 17px 18px;
    box-shadow: 0 3px 12px rgba(20,36,59,.035);
}

[data-testid="stMetricLabel"] {
    color: #64748b !important;
    font-weight: 600 !important;
    font-size: .84rem !important;
}

[data-testid="stMetricValue"] {
    color: #14243b !important;
    font-size: 1.55rem !important;
    font-weight: 800 !important;
    letter-spacing: -0.035em !important;
}

[data-testid="stMetricDelta"] {
    font-size: .78rem !important;
}

[data-testid="stVerticalBlockBorderWrapper"] {
    border-color: #e4eaf2 !important;
    border-radius: 16px !important;
}

[data-testid="stForm"] {
    background: white;
    border: 1px solid #e4eaf2;
    border-radius: 16px;
    padding: 18px;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    border-bottom: 1px solid #e4eaf2;
}

.stTabs [data-baseweb="tab"] {
    border-radius: 10px 10px 0 0;
    font-weight: 700;
    color: #52657f;
    padding: 10px 18px;
}

.stTabs [aria-selected="true"] {
    color: #2563eb !important;
    background: #eaf2ff;
    border-bottom: 3px solid #2563eb;
}

/* Tables and charts */
div[data-testid="stDataFrame"] {
    border: 1px solid #e4eaf2;
    border-radius: 12px;
    overflow: hidden;
}

div[data-testid="stPlotlyChart"] {
    background: white;
    border: 1px solid #e4eaf2;
    border-radius: 16px;
    padding: 7px;
}

/* Header */
.hero {
    background: linear-gradient(115deg, #14243b, #244d81);
    border-radius: 22px;
    padding: 29px 34px;
    color: white;
    margin: 4px 0 22px;
}

.hero .eyebrow {
    font-size: .76rem;
    font-weight: 800;
    letter-spacing: .16em;
    color: #a8c9ff;
    text-transform: uppercase;
}

.hero h1 {
    color: white !important;
    margin: .35rem 0 .5rem;
    font-size: 2rem !important;
}

.hero p {
    color: #dce9fa;
    margin: 0;
    max-width: 780px;
    line-height: 1.65;
    font-size: .95rem;
}

.section-intro {
    color: #64748b;
    font-size: .93rem;
    margin-top: -6px;
    margin-bottom: 14px;
}

.note {
    background: #eff6ff;
    border-left: 3px solid #2563eb;
    border-radius: 8px;
    padding: 13px 16px;
    color: #334155;
    font-size: .91rem;
    line-height: 1.6;
}

.small-label {
    font-size: .78rem;
    font-weight: 800;
    letter-spacing: .09em;
    color: #64748b;
    text-transform: uppercase;
}
</style>
""", unsafe_allow_html=True)

# ============================================================
# LOAD DATA
# ============================================================

@st.cache_data
def load_all():
    with open(DATA / "model_results.json", encoding="utf-8") as f:
        results = json.load(f)

    posts = pd.read_pickle(DATA / "final_predictions.pkl")

    files = {
        "tfidf": "top_tfidf_terms_per_class.csv",
        "keywords": "top_keywords_per_class.csv",
        "platform": "class_counts_by_platform.csv",
        "classes": "class_counts.csv"
    }

    extras = {
        k: pd.read_csv(DATA / v)
        if (DATA / v).exists()
        else pd.DataFrame()
        for k, v in files.items()
    }

    return results, posts, extras


try:
    result, posts, extras = load_all()

except Exception as exc:
    st.error(f"Could not load dashboard data: {exc}")
    st.info(
        "Place app.py beside a data folder containing "
        "model_results.json and final_predictions.pkl."
    )
    st.stop()

models = result["models"]
labels = result["labels"]

rf = [
    m for m in models
    if m["family"] == "Random Forest"
]

xlmr = [
    m for m in models
    if m["family"] == "XLM-RoBERTa"
]

best = max(
    models,
    key=lambda m: m["metrics"]["Accuracy"]
)

# ============================================================
# HELPER FUNCTIONS
# ============================================================

def model_label(m):
    return m["name"]


def find_model(family, preprocessing, lr=None, tuned=None):

    for m in models:

        if m["family"] != family:
            continue

        if m.get("preprocessing") != preprocessing:
            continue

        if family == "XLM-RoBERTa":
            token = "5e5" if lr == "5e-05" else "3e5"

            if token not in m["id"]:
                continue

        if family == "Random Forest" and tuned is not None:
            if ("Tuned" in m["name"]) != tuned:
                continue

        return m

    return None


def metric_row(m):

    metric = m["metrics"]

    cols = st.columns(4)

    names = [
        "Accuracy",
        "Weighted F1",
        "Macro F1",
        "Weighted recall"
    ]

    keys = [
        "Accuracy",
        "F1 (Weighted)",
        "F1 (Macro)",
        "Recall (Weighted)"
    ]

    for col, label, key in zip(cols, names, keys):
        col.metric(label, f"{metric[key]:.2f}%")


def comparison_table(subset):

    rows = []

    for m in subset:
        x = m["metrics"]

        rows.append({
            "Model": m["name"],
            "Accuracy": x["Accuracy"],
            "Weighted F1": x["F1 (Weighted)"],
            "Macro F1": x["F1 (Macro)"],
            "Precision": x["Precision (Weighted)"],
            "Recall": x["Recall (Weighted)"]
        })

    frame = pd.DataFrame(rows)

    if frame.empty:
        st.info("No models available.")
        return

    cols = [c for c in frame if c != "Model"]

    styled = (
        frame.style
        .format({c: "{:.2f}%" for c in cols})
        .background_gradient(
            subset=["Accuracy", "Weighted F1", "Macro F1"],
            cmap="Blues"
        )
    )

    st.dataframe(
        styled,
        hide_index=True,
        use_container_width=True
    )


def performance_chart(
    subset,
    metric_keys=("Accuracy", "F1 (Weighted)", "F1 (Macro)")
):

    records = []

    for m in subset:
        for key in metric_keys:

            metric_name = (
                key.replace("F1 (Weighted)", "Weighted F1")
                   .replace("F1 (Macro)", "Macro F1")
            )

            records.append({
                "Model": m["name"],
                "Metric": metric_name,
                "Score": m["metrics"][key]
            })

    if not records:
        return

    fig = px.bar(
        pd.DataFrame(records),
        x="Score",
        y="Model",
        color="Metric",
        orientation="h",
        barmode="group",
        text="Score",
        color_discrete_map={
            "Accuracy": BLUE,
            "Weighted F1": TEAL,
            "Macro F1": "#8b5cf6"
        },
        template="plotly_white"
    )

    fig.update_traces(
        texttemplate="%{text:.2f}%",
        textposition="outside",
        cliponaxis=False
    )

    fig.update_layout(
        height=max(300, 115 * len(subset)),
        margin=dict(l=12, r=65, t=30, b=15),
        xaxis_title="Score (%)",
        yaxis_title="",
        legend=dict(
            orientation="h",
            y=1.14,
            x=0
        ),
        font=dict(
            family="Plus Jakarta Sans",
            color=NAVY
        ),
        plot_bgcolor="white"
    )

    fig.update_xaxes(
        range=[0, 108],
        gridcolor="#edf1f7"
    )

    fig.update_yaxes(
        autorange="reversed",
        tickfont=dict(size=11)
    )

    st.plotly_chart(fig, use_container_width=True)


def confusion(m):

    cm = np.asarray(
        m["confusion_matrix"],
        dtype=int
    )

    short = (
        ["Human", "Road / Env.", "Unknown", "Vehicle"]
        if len(labels) == 4
        else labels
    )

    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=short,
            y=short,
            colorscale=[
                [0, "#f0f6ff"],
                [.35, "#91b9e7"],
                [1, "#1d4e89"]
            ],
            showscale=False,
            hovertemplate=(
                "Actual: %{y}<br>"
                "Predicted: %{x}<br>"
                "Count: %{z}<extra></extra>"
            )
        )
    )

    for i in range(len(cm)):
        for j in range(len(cm[i])):

            fig.add_annotation(
                x=short[j],
                y=short[i],
                text=str(cm[i, j]),
                showarrow=False,
                font=dict(
                    size=15,
                    color=(
                        "white"
                        if cm[i, j] > cm.max() * .55
                        else NAVY
                    )
                )
            )

    fig.update_layout(
        height=420,
        margin=dict(t=30, b=55, l=15, r=15),
        xaxis_title="Predicted category",
        yaxis_title="Actual category",
        font=dict(
            family="Plus Jakarta Sans",
            color=NAVY
        ),
        plot_bgcolor="white"
    )

    fig.update_yaxes(autorange="reversed")

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    correct = int(np.trace(cm))
    total = int(cm.sum())

    st.caption(
        f"{correct:,} correctly classified · "
        f"{total - correct:,} misclassified · "
        f"{total:,} test records"
    )


def report(m):

    rows = []

    for label in labels:

        r = m.get("report", {}).get(label, {})

        rows.append({
            "Category": label,
            "Precision": r.get("precision", 0),
            "Recall": r.get("recall", 0),
            "F1": r.get("f1", r.get("f1-score", 0)),
            "Support": r.get("support", 0)
        })

    d = pd.DataFrame(rows)

    styled = (
        d.style
        .format({
            "Precision": "{:.3f}",
            "Recall": "{:.3f}",
            "F1": "{:.3f}"
        })
        .background_gradient(
            subset=["F1"],
            cmap="Blues"
        )
    )

    st.dataframe(
        styled,
        use_container_width=True,
        hide_index=True
    )


def model_detail(subset, key):

    if not subset:
        return

    choice = st.selectbox(
        "Inspect a model",
        subset,
        format_func=model_label,
        key=key
    )

    left, right = st.columns(
        [1.15, 1],
        gap="large"
    )

    with left:
        st.markdown("#### Confusion matrix")
        confusion(choice)

    with right:
        st.markdown("#### Classification report")
        report(choice)

        if choice.get("hyperparameters"):
            with st.expander("Hyperparameters"):
                st.json(choice["hyperparameters"])


def delta_comparison(a, b):

    if not a or not b:
        st.warning(
            "Matching model results were not found "
            "in model_results.json."
        )
        return

    cols = st.columns(3)

    keys = [
        "Accuracy",
        "F1 (Weighted)",
        "F1 (Macro)"
    ]

    names = [
        "Accuracy difference",
        "Weighted F1 difference",
        "Macro F1 difference"
    ]

    for col, key, label in zip(cols, keys, names):

        difference = (
            a["metrics"][key] -
            b["metrics"][key]
        )

        col.metric(
            label,
            f"{difference:+.2f} pp"
        )

    st.caption(
        "Manglish minus No Manglish. "
        "Positive values favour Manglish; "
        "differences are descriptive, not "
        "statistical significance tests."
    )


def feature_table(key, heading):

    st.markdown(f"#### {heading}")

    d = extras[key]

    if d.empty:
        st.info(
            "Optional feature CSV not found "
            "in the data folder."
        )

    else:
        st.dataframe(
            d,
            use_container_width=True,
            hide_index=True,
            height=310
        )


# ============================================================
# DASHBOARD HEADER
# ============================================================

st.markdown("""
<div class="hero">
    <div class="eyebrow">
        CSP650 · Final Year Project
    </div>

    <h1>Road Accident Cause Classification</h1>

    <p>
        Exploring accident-related discussions from Malaysian
        social media through text preprocessing, Random Forest
        and XLM-RoBERTa. A clear view of the dataset,
        extracted features and model evaluation.
    </p>
</div>
""", unsafe_allow_html=True)

# ============================================================
# MAIN NAVIGATION
# ============================================================

home, features, performance = st.tabs([
    "01  Overview",
    "02  Dataset & features",
    "03  Model evaluation"
])

# ============================================================
# TAB 1: OVERVIEW
# ============================================================

with home:

    st.subheader("Dataset at a glance")

    st.markdown(
        '<p class="section-intro">'
        'Explore the distribution of accident-related posts '
        'across platforms and cause categories.'
        '</p>',
        unsafe_allow_html=True
    )

    with st.expander("Filter posts", expanded=False):

        a, b = st.columns(2)

        with a:

            platform_opts = sorted(
                posts["platform"].dropna().unique().tolist()
            )

            selected_platforms = st.multiselect(
                "Platform",
                platform_opts,
                default=platform_opts
            )

        with b:

            cause_opts = sorted(
                posts["cause_category"].dropna().unique().tolist()
            )

            selected_causes = st.multiselect(
                "Cause category",
                cause_opts,
                default=cause_opts
            )

    filtered = posts[
        posts["platform"].isin(selected_platforms)
        & posts["cause_category"].isin(selected_causes)
    ]

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Posts displayed",
        f"{len(filtered):,}"
    )

    c2.metric(
        "Platforms",
        f"{filtered['platform'].nunique()}"
    )

    c3.metric(
        "Cause categories",
        f"{filtered['cause_category'].nunique()}"
    )

    most_common = (
        str(filtered["cause_category"].mode().iloc[0])
        if len(filtered)
        else "—"
    )

    c4.metric("Most common cause", most_common)

    left, right = st.columns(
        [1.35, 1],
        gap="large"
    )

    with left:

        st.markdown("#### Distribution by accident cause")

        counts = (
            filtered["cause_category"]
            .value_counts()
            .rename_axis("Cause")
            .reset_index(name="Posts")
        )

        if len(counts):

            fig = px.bar(
                counts,
                x="Posts",
                y="Cause",
                orientation="h",
                text="Posts",
                color="Cause",
                color_discrete_map=COLORS,
                template="plotly_white"
            )

            fig.update_traces(
                textposition="outside",
                cliponaxis=False
            )

            fig.update_layout(
                height=355,
                showlegend=False,
                margin=dict(
                    t=20, l=5, r=55, b=20
                ),
                xaxis_title="Number of posts",
                yaxis_title="",
                font=dict(
                    family="Plus Jakarta Sans",
                    color=NAVY
                )
            )

            fig.update_yaxes(autorange="reversed")

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:
            st.info("No posts match the filters.")

    with right:

        st.markdown("#### Social media platforms")

        counts = (
            filtered["platform"]
            .value_counts()
            .rename_axis("Platform")
            .reset_index(name="Posts")
        )

        if len(counts):

            fig = px.pie(
                counts,
                names="Platform",
                values="Posts",
                hole=.65,
                color_discrete_sequence=[
                    BLUE,
                    TEAL,
                    "#8b5cf6"
                ],
                template="plotly_white"
            )

            fig.update_layout(
                height=355,
                margin=dict(
                    t=20, l=10, r=10, b=10
                ),
                legend=dict(
                    orientation="h",
                    y=-.1
                ),
                font=dict(
                    family="Plus Jakarta Sans",
                    color=NAVY
                )
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    # --------------------------------------------------------
    # SAMPLE POSTS
    # --------------------------------------------------------

    st.markdown("#### Example social media posts")

    st.caption(
        "Examples are drawn from the dataset's "
        "cause_category column; they are not new "
        "predictions made by this dashboard."
    )

    confirmed = filtered[
        filtered["cause_category"] != "Unknown"
    ]

    examples = confirmed.sample(
        n=min(6, len(confirmed)),
        random_state=42
    )

    if examples.empty:

        st.info(
            "No examples available with "
            "the selected filters."
        )

    else:

        for _, r in examples.iterrows():

            with st.container(border=True):

                platform = html.escape(
                    str(r.get("platform", ""))
                )

                category = html.escape(
                    str(r.get("cause_category", ""))
                )

                st.markdown(
                    f"**{platform}** · {category}"
                )

                title = r.get("post_title")

                if pd.notna(title) and str(title).strip():

                    st.markdown(
                        "**" +
                        html.escape(str(title)[:130]) +
                        "**"
                    )

                st.write(
                    str(r.get("text_content", ""))[:430]
                )

# ============================================================
# TAB 2: DATASET & FEATURES
# ============================================================

with features:

    st.subheader(
        "Text preprocessing & extracted features"
    )

    st.markdown(
        '<p class="section-intro">'
        'Evidence for dataset understanding, '
        'Manglish handling and text feature extraction.'
        '</p>',
        unsafe_allow_html=True
    )

    st.markdown("#### Preprocessing impact")

    a, b, c = st.columns(3)

    a.metric(
        "Different final tokenized records",
        "88.08%"
    )

    b.metric(
        "Records with differences",
        "14,225"
    )

    c.metric(
        "Compared records",
        "16,150"
    )

    st.caption(
        "These values refer to the previously calculated "
        "tokenized-text comparison, not exclusively "
        "to Manglish word replacement."
    )

    st.divider()

    st.markdown("### Dataset distribution")

    a, b = st.columns(2, gap="large")

    with a:
        feature_table(
            "platform",
            "Class counts by platform"
        )

    with b:
        feature_table(
            "classes",
            "Overall class counts"
        )

    st.markdown("### Extracted textual features")

    a, b = st.columns(2, gap="large")

    with a:
        feature_table(
            "keywords",
            "Top keywords per class"
        )

    with b:
        feature_table(
            "tfidf",
            "Top TF-IDF terms per class"
        )

# ============================================================
# TAB 3: MODEL EVALUATION
# ============================================================

with performance:

    st.subheader("Model evaluation")

    st.markdown(
        '<p class="section-intro">'
        'Eight experiments across Random Forest and '
        'XLM-RoBERTa, with and without Manglish normalization.'
        '</p>',
        unsafe_allow_html=True
    )

    # --------------------------------------------------------
    # BEST MODEL
    # --------------------------------------------------------

    st.markdown(
        '<div class="small-label">'
        'Highest test accuracy'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        f"### {html.escape(best['name'])}"
    )

    st.caption(
        f"{best['family']} · "
        f"{best.get('preprocessing', 'Not specified')} · "
        "Selected by accuracy"
    )

    metric_row(best)

    st.markdown(
        '<div class="note">'
        'The accuracy-leading model is not necessarily '
        'the best for every class. Review <b>Macro F1</b> '
        'as well because Road/Environmental Factors '
        'has comparatively few test examples.'
        '</div>',
        unsafe_allow_html=True
    )

    st.divider()

    # --------------------------------------------------------
    # COMPARISON NAVIGATION
    # --------------------------------------------------------

    section = st.segmented_control(
        "Explore results",
        [
            "Manglish impact",
            "XLM-RoBERTa",
            "Random Forest",
            "All models"
        ],
        default="Manglish impact"
    )

    # --------------------------------------------------------
    # MANGLISH IMPACT
    # --------------------------------------------------------

    if section == "Manglish impact":

        st.markdown(
            "### Effect of Manglish normalization"
        )

        family = st.radio(
            "Model family",
            ["XLM-RoBERTa", "Random Forest"],
            horizontal=True
        )

        if family == "XLM-RoBERTa":

            lr = st.selectbox(
                "Learning rate",
                ["5e-05", "3e-05"]
            )

            a = find_model(
                family,
                "Manglish",
                lr=lr
            )

            b = find_model(
                family,
                "No Manglish",
                lr=lr
            )

        else:

            config = st.selectbox(
                "Random Forest configuration",
                ["Tuned", "Baseline"]
            )

            a = find_model(
                family,
                "Manglish",
                tuned=config == "Tuned"
            )

            b = find_model(
                family,
                "No Manglish",
                tuned=config == "Tuned"
            )

        if a and b:

            comparison_table([a, b])

            st.markdown(
                "#### Manglish advantage / disadvantage"
            )

            delta_comparison(a, b)

            st.markdown("#### Detailed comparison")

            choice = st.selectbox(
                "View confusion matrix and per-class scores",
                [a, b],
                format_func=model_label,
                key="impact_choice"
            )

            left, right = st.columns(
                [1.1, 1],
                gap="large"
            )

            with left:
                confusion(choice)

            with right:
                report(choice)

        else:

            st.warning(
                "Matching model configurations are "
                "missing from model_results.json."
            )

    # --------------------------------------------------------
    # XLM-ROBERTA
    # --------------------------------------------------------

    elif section == "XLM-RoBERTa":

        st.markdown(
            "### XLM-RoBERTa experiments"
        )

        comparison_table(xlmr)

        performance_chart(xlmr)

        with st.expander("Training settings"):

            st.write(
                "Reported setup: 6 epochs, "
                "per-device batch size 16, "
                "gradient accumulation 8, "
                "effective batch size 128. "
                "Learning rates compared: "
                "3e-05 and 5e-05."
            )

        model_detail(
            xlmr,
            "xlmr_detail"
        )

    # --------------------------------------------------------
    # RANDOM FOREST
    # --------------------------------------------------------

    elif section == "Random Forest":

        st.markdown(
            "### Random Forest experiments"
        )

        comparison_table(rf)

        performance_chart(rf)

        model_detail(
            rf,
            "rf_detail"
        )

    # --------------------------------------------------------
    # ALL MODELS
    # --------------------------------------------------------

    else:

        st.markdown(
            "### Overall model benchmark"
        )

        comparison_table(models)

        performance_chart(models)

        rows = []

        for key, label in [
            ("Accuracy", "Accuracy"),
            ("F1 (Weighted)", "Weighted F1"),
            ("F1 (Macro)", "Macro F1")
        ]:

            winner = max(
                models,
                key=lambda m: m["metrics"][key]
            )

            rows.append({
                "Metric": label,
                "Top model": winner["name"],
                "Score": (
                    f"{winner['metrics'][key]:.2f}%"
                )
            })

        st.markdown(
            "#### Best model for each metric"
        )

        st.dataframe(
            pd.DataFrame(rows),
            hide_index=True,
            use_container_width=True
        )

        model_detail(
            models,
            "all_detail"
        )

# ============================================================
# FOOTER
# ============================================================

st.caption(
    "CSP650 · Road Accident Cause Classification · "
    "Metrics are loaded from model_results.json; "
    "dataset summaries are loaded from final_predictions.pkl."
)
