"""
Road Accident Cause Dashboard — Streamlit App
================================================
Two tabs: Home (public-facing) and Model Performance (technical).
Sidebar filters: Platform, Cause Category, State/Region (no date filter).
Data source: static, pre-processed predictions (NOT real-time).

Model Performance charts are drawn in HTML/CSS (see viz.py) from
data/model_results.json — no PNG images are used.
"""

import json

import pandas as pd
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components

import viz

# =====================================================================
# PAGE CONFIG + THEME-MATCHED PLOTLY DEFAULTS
# =====================================================================
st.set_page_config(
    page_title="Road Accident Cause Dashboard",
    page_icon="🚧",
    layout="wide",
)

# Home-tab charts use the same validated colour order as the HTML charts
px.defaults.color_discrete_sequence = [viz.SERIES[k][0] for k in (1, 2, 3, 4)]


def get_mode():
    """'dark' or 'light', following the Streamlit theme (falls back to light)."""
    try:
        return "dark" if st.context.theme.type == "dark" else "light"
    except Exception:
        return "light"


MODE = get_mode()


def show_html(html, height):
    """Render a self-contained HTML chart (built in viz.py from our own numbers)."""
    if hasattr(st, "iframe"):          # newer Streamlit: auto-size to the content
        st.iframe(html, height="content")
    else:                              # older Streamlit
        components.html(html, height=height, scrolling=False)

# =====================================================================
# DATA LOADING (cached — static, pre-processed data)
# =====================================================================
@st.cache_data
def load_predictions():
    """
    Final predicted dataset (output of the best model, XLM-R LR 5e-05).
    Expected columns: platform, cause_category, state_region,
    text_content, post_title (optional), engagement_count (optional).
    """
    return pd.read_pickle("data/final_predictions.pkl")


@st.cache_data
def load_results():
    with open("data/model_results.json", encoding="utf-8") as f:
        return json.load(f)


df = load_predictions()
results = load_results()
LABELS = results["labels"]
MODELS = results["models"]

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
# TAB 1: HOME (public-facing — best model's predictions only)
# ---------------------------------------------------------------------
with tab_home:
    st.title("Road Accident Cause Insights")
    st.caption("Predicted causes of road accidents from Malaysian social media (X, Reddit, Facebook)")

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Posts Analyzed", f"{len(filtered_df):,}")
    c2.metric("Platforms Covered", filtered_df["platform"].nunique())
    c3.metric("Regions Covered", filtered_df["state_region"].nunique())

    st.markdown("### Cause Category Distribution")
    cause_counts = filtered_df["cause_category"].value_counts().reset_index()
    cause_counts.columns = ["Cause Category", "Count"]
    fig_cause = px.bar(cause_counts, x="Cause Category", y="Count", text="Count")
    fig_cause.update_traces(marker_color=viz.SERIES[1][0])
    st.plotly_chart(fig_cause, width="stretch")

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("### Distribution by Platform")
        platform_counts = filtered_df["platform"].value_counts().reset_index()
        platform_counts.columns = ["Platform", "Count"]
        st.plotly_chart(px.pie(platform_counts, names="Platform", values="Count", hole=0.4),
                        width="stretch")
    with col_b:
        st.markdown("### Top Regions")
        region_counts = filtered_df["state_region"].value_counts().head(10).reset_index()
        region_counts.columns = ["Region", "Count"]
        fig_region = px.bar(region_counts, x="Count", y="Region", orientation="h")
        fig_region.update_traces(marker_color=viz.SERIES[1][0])
        st.plotly_chart(fig_region, width="stretch")

    st.markdown("### Sample Posts")
    cols = [c for c in ["platform", "cause_category", "state_region", "post_title", "text_content"]
            if c in filtered_df.columns]
    st.dataframe(filtered_df[cols].head(20), width="stretch")

# ---------------------------------------------------------------------
# TAB 2: MODEL PERFORMANCE (technical — all models, HTML/CSS charts)
# ---------------------------------------------------------------------
with tab_model:
    st.title("Model Performance")
    st.caption("Evaluation on the held-out 20% test set (stratified split, random_state=42).")

    # ---- Section 1: comparison across models ------------------------
    family = st.radio(
        "Show",
        ["All models", "XLM-RoBERTa", "Random Forest"],
        horizontal=True,
    )
    shown = [m for m in MODELS if family == "All models" or m["family"] == family]

    html, h = viz.metric_bars_html(
        shown,
        title="Model comparison",
        subtitle="Accuracy, weighted precision/recall, macro F1 and weighted F1 (higher is better). "
                 "Macro F1 weights every class equally, so it exposes weak minority-class results.",
        mode=MODE,
    )
    show_html(html, h)

    # ---- Section 2: one model in detail ------------------------------
    st.markdown("### Model detail")
    names = [m["name"] for m in MODELS]
    choice = st.selectbox("Select model", names, index=0)
    model = next(m for m in MODELS if m["name"] == choice)

    # Metric cards: Accuracy / Precision / Recall (no standalone F1 card — see wireframe)
    k1, k2, k3 = st.columns(3)
    k1.metric("Accuracy", f"{model['metrics']['Accuracy']:.2f}%")
    k2.metric("Precision (Weighted)", f"{model['metrics']['Precision (Weighted)']:.2f}%")
    k3.metric("Recall (Weighted)", f"{model['metrics']['Recall (Weighted)']:.2f}%")

    # Confusion matrix (HTML heatmap)
    if model.get("confusion_matrix"):
        html, h = viz.confusion_matrix_html(
            model["confusion_matrix"], LABELS,
            title=f"Confusion matrix — {model['name']}",
            subtitle="Rows are the true cause, columns are the predicted cause. "
                     "Colour shows the share of each true class; the number is the post count.",
            mode=MODE,
        )
        show_html(html, h)
    else:
        st.info(
            f"Confusion matrix for **{model['name']}** hasn't been added yet. "
            "Open `data/model_results.json`, find this model and replace "
            "`\"confusion_matrix\": null` with the 4×4 counts "
            "(rows = actual, columns = predicted, same class order as `labels`)."
        )

    # Per-class table
    html, h = viz.class_table_html(
        model["report"], LABELS,
        title=f"Per-class results — {model['name']}",
        subtitle="Small classes have few test posts, so their scores move a lot with a handful of predictions.",
        mode=MODE,
    )
    show_html(html, h)
