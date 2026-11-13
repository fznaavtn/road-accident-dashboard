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
    initial_sidebar_state="collapsed",
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

# ============================================================
# DESIGN TOKENS (match .streamlit/config.toml)
# ============================================================

PRIMARY = "#2a78d6"
PRIMARY_DARK = "#1d5aa8"
PRIMARY_SOFT = "#e6f0fb"
BG = "#fcfcfb"
BG_SOFT = "#f3f2ef"
TEXT = "#0b0b0b"
MUTED = "#6b6f76"
BORDER = "#e7e5e0"

# One fixed colour per cause, used in EVERY chart, badge and card,
# so people learn the colours once and read faster.
CAUSE_COLORS = {
    "Human Factors": "#2a78d6",
    "Vehicle Factors": "#e08a1e",
    "Road/Environmental Factors": "#2a9d8f",
    "Unknown": "#9aa0a6",
}
CAUSE_BADGE = {  # (background, text)
    "Human Factors": ("#e6f0fb", "#1d5aa8"),
    "Vehicle Factors": ("#fdf0dc", "#a15f0c"),
    "Road/Environmental Factors": ("#dff3f0", "#1b6f66"),
    "Unknown": ("#eceef0", "#555a60"),
}
SERIES_COLORS = ["#2a78d6", "#6aa6ea", "#2a9d8f", "#e08a1e", "#8a5cd6"]

# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"], [class*="st-"] {{
    font-family: 'Plus Jakarta Sans', sans-serif !important;
}}
.stApp {{ background-color: {BG}; }}
.block-container {{ padding-top: 1.5rem; max-width: 1280px; }}
#MainMenu, footer {{ visibility: hidden; }}

h1, h2, h3, h4, h5 {{
    color: {TEXT} !important;
    font-weight: 700 !important;
    letter-spacing: -0.02em;
}}

/* ---------- Hero banner ---------- */
.hero {{
    background: linear-gradient(120deg, {PRIMARY_DARK} 0%, {PRIMARY} 55%, #5aa0ea 100%);
    border-radius: 20px;
    padding: 34px 38px;
    color: white;
    margin-bottom: 22px;
    box-shadow: 0 12px 28px -12px rgba(42,120,214,0.55);
    position: relative;
    overflow: hidden;
}}
.hero:after {{
    content: "";
    position: absolute; right: -60px; top: -60px;
    width: 240px; height: 240px; border-radius: 50%;
    background: rgba(255,255,255,0.10);
}}
.hero h1 {{ color: white !important; margin: 0 0 8px 0; font-size: 2.1rem; }}
.hero p {{ margin: 0; font-size: 1.02rem; opacity: 0.92; max-width: 760px; }}
.hero .pill {{
    display: inline-block; background: rgba(255,255,255,0.18);
    border: 1px solid rgba(255,255,255,0.3);
    border-radius: 999px; padding: 4px 14px; font-size: 0.78rem;
    font-weight: 600; margin: 14px 8px 0 0;
}}

/* ---------- Section headers ---------- */
.section-title {{ margin: 28px 0 2px 0; font-size: 1.25rem; font-weight: 800; color: {TEXT}; }}
.section-sub {{ color: {MUTED}; font-size: 0.92rem; margin-bottom: 12px; }}

/* ---------- Insight callout ---------- */
.insight {{
    background: {PRIMARY_SOFT};
    border-left: 5px solid {PRIMARY};
    border-radius: 12px;
    padding: 14px 18px;
    margin: 6px 0 18px 0;
    color: {TEXT};
    font-size: 0.98rem;
}}

/* ---------- Cards ---------- */
[data-testid="stVerticalBlockBorderWrapper"] {{
    background-color: #ffffff;
    border: 1px solid {BORDER};
    border-radius: 16px;
    box-shadow: 0 2px 6px rgba(20,20,20,0.04);
    padding: 8px;
}}

/* ---------- Metric cards ---------- */
[data-testid="stMetric"] {{
    background: #ffffff;
    border: 1px solid {BORDER};
    border-top: 4px solid {PRIMARY};
    padding: 18px 16px;
    border-radius: 14px;
    box-shadow: 0 2px 6px rgba(20,20,20,0.04);
    transition: transform .2s ease, box-shadow .2s ease;
}}
[data-testid="stMetric"]:hover {{
    transform: translateY(-3px);
    box-shadow: 0 10px 20px -8px rgba(42,120,214,0.35);
}}
[data-testid="stMetricLabel"],
[data-testid="stMetricLabel"] > div,
[data-testid="stMetricLabel"] p {{
    font-weight: 600 !important;
    color: {MUTED} !important;
    font-size: 0.78rem !important;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    white-space: normal !important;
    overflow: visible !important;
    text-overflow: clip !important;
}}
[data-testid="stMetricValue"] {{
    font-weight: 800 !important;
    color: {TEXT} !important;
    font-size: 1.75rem !important;
    padding-top: 6px;
}}
[data-testid="stMetricValue"] > div {{ overflow: visible !important; text-overflow: clip !important; }}

/* ---------- Filter form ---------- */
[data-testid="stForm"] {{
    background: #ffffff;
    border: 1px solid {BORDER};
    border-radius: 16px;
    padding: 20px 24px;
    margin-bottom: 18px;
    box-shadow: 0 2px 6px rgba(20,20,20,0.04);
}}
[data-testid="stFormSubmitButton"] button {{
    background: {PRIMARY} !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 700 !important;
    padding: 6px 26px !important;
    transition: all .2s;
}}
[data-testid="stFormSubmitButton"] button:hover {{
    background: {PRIMARY_DARK} !important;
    box-shadow: 0 6px 14px rgba(42,120,214,0.35) !important;
}}

/* ---------- Tabs ---------- */
.stTabs [data-baseweb="tab-list"] {{
    gap: 8px;
    background: {BG_SOFT};
    padding: 6px;
    border-radius: 14px;
    margin-bottom: 22px;
}}
.stTabs [data-baseweb="tab"] {{
    background: transparent;
    border-radius: 10px;
    padding: 10px 22px;
    font-weight: 700;
    color: {MUTED};
    border: none;
}}
.stTabs [aria-selected="true"] {{
    background: #ffffff;
    color: {PRIMARY} !important;
    box-shadow: 0 2px 8px rgba(20,20,20,0.08);
}}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {{ display: none; }}

/* ---------- Manglish table ---------- */
.manglish-table {{
    width: 100%; border-collapse: separate; border-spacing: 0;
    margin: 12px 0 24px 0; font-size: 15px;
    border-radius: 14px; overflow: hidden; border: 1px solid {BORDER};
    background: white;
}}
.manglish-table th {{ font-weight: 700; padding: 14px 18px; text-align: left; border-bottom: 2px solid {BORDER}; }}
.manglish-table th:first-child {{ background: #fdecec; color: #9b2c2c; }}
.manglish-table th:last-child {{ background: #e3f5ea; color: #1f6b3d; }}
.manglish-table td {{ padding: 12px 18px; border-bottom: 1px solid {BORDER}; }}
.manglish-table tr:last-child td {{ border-bottom: none; }}
.manglish-table td:first-child {{ color: #9b2c2c; background: #fffafa; width: 50%; border-right: 1px solid {BORDER}; }}
.manglish-table td:last-child {{ font-weight: 600; color: #1f6b3d; background: #fafffc; width: 50%; }}

hr {{ border-color: {BORDER} !important; }}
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
    with open(DATA_DIR / "model_results.json", "r", encoding="utf-8") as file:
        return json.load(file)

@st.cache_data
def load_feature_data():
    filenames = {
        "tfidf": "top_tfidf_terms_per_class.csv",
        "keywords": "top_keywords_per_class.csv",
        "platform_counts": "class_counts_by_platform.csv",
        "class_counts": "class_counts.csv",
    }
    result = {}
    for key, filename in filenames.items():
        path = DATA_DIR / filename
        result[key] = pd.read_csv(path) if path.exists() else pd.DataFrame()
    return result

@st.cache_data
def load_normalization_data():
    path = DATA_DIR / "normalization_comparison.xlsx"
    return pd.read_excel(path) if path.exists() else None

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
rf_models = [m for m in all_models if m["family"] == "Random Forest"]
xlmr_models = [m for m in all_models if m["family"] == "XLM-RoBERTa"]
best_overall = max(all_models, key=lambda m: m["metrics"]["Accuracy"])

# ============================================================
# HELPER FUNCTIONS
# ============================================================

def section(title, subtitle=""):
    sub = f'<div class="section-sub">{subtitle}</div>' if subtitle else ""
    st.markdown(f'<div class="section-title">{title}</div>{sub}', unsafe_allow_html=True)

def style_fig(fig, height=None):
    fig.update_layout(
        font=dict(family="Plus Jakarta Sans, sans-serif", color=TEXT, size=13),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    if height:
        fig.update_layout(height=height)
    return fig

def show_comparison(models):
    if not models:
        st.warning("No model results available.")
        return

    def sort_key(m):
        name = m.get("name", "")
        family = m.get("family", "")
        prep = m.get("preprocessing", "")
        if not prep:
            if "No Manglish" in name: prep = "No Manglish"
            elif "Manglish" in name: prep = "Manglish"
            else: prep = "Z_Other"
        base_name = name.replace("No Manglish", "").replace("Manglish", "").replace("—", "").replace("-", "").strip(" ()")
        return (family, base_name, prep)

    sorted_models = sorted(models, key=sort_key)
    multi_data = {}
    display_metrics = ["Accuracy", "Precision", "Recall", "Macro-F1", "Weighted-F1"]

    for model in sorted_models:
        family = model.get("family", "Model")
        name = model["name"]
        metrics = model["metrics"]
        multi_data[(family, name)] = [
            metrics.get("Accuracy", 0), metrics.get("Precision (Weighted)", 0),
            metrics.get("Recall (Weighted)", 0), metrics.get("F1 (Macro)", 0), metrics.get("F1 (Weighted)", 0),
        ]

    comparison_df = pd.DataFrame(multi_data, index=display_metrics)
    comparison_df.index.name = "Evaluation Metric"

    section("🔢 Performance Metrics", "Darker blue = higher score.")
    styled = comparison_df.style.format("{:.2f}%").background_gradient(cmap="Blues", axis=1)
    st.dataframe(styled, use_container_width=True)

    flat_rows = []
    for model in sorted_models:
        metrics = model["metrics"]
        flat_rows.append({
            "Model": model["name"], "Accuracy": metrics.get("Accuracy", 0),
            "Precision": metrics.get("Precision (Weighted)", 0), "Recall": metrics.get("Recall (Weighted)", 0),
            "Macro-F1": metrics.get("F1 (Macro)", 0), "Weighted-F1": metrics.get("F1 (Weighted)", 0),
        })

    flat_df = pd.DataFrame(flat_rows)
    section("📊 Performance Chart", "Taller bar = better. Compare models side by side.")
    melted = flat_df.melt(id_vars=["Model"], value_vars=display_metrics, var_name="Metric", value_name="Score")

    fig = px.bar(
        melted, x="Model", y="Score", color="Metric", barmode="group", text="Score",
        template="plotly_white", color_discrete_sequence=SERIES_COLORS,
        category_orders={"Model": [m["name"] for m in sorted_models]},
    )
    fig.update_traces(
        texttemplate="%{text:.1f}", textposition="outside", marker_line_width=0,
        hovertemplate="<b>%{x}</b><br>%{fullData.name}: %{y:.2f}%<extra></extra>",
    )
    fig.update_layout(
        xaxis_title="", yaxis_title="Score (%)",
        legend=dict(orientation="h", y=1.14, title_text=""),
        margin=dict(t=90, b=90, l=30, r=20),
    )
    fig.update_yaxes(range=[0, 108], showgrid=True, gridcolor="#eeece8")
    style_fig(fig, 520)
    with st.container(border=True):
        st.plotly_chart(fig, use_container_width=True)

def show_confusion_matrix(model):
    """Four-class matrix with row recall, column precision and summary metrics."""
    cm = np.asarray(model["confusion_matrix"], dtype=int)
    n = len(labels)
    if cm.shape != (n, n):
        st.error("Confusion matrix dimensions do not match the configured labels.")
        return

    row_totals = cm.sum(axis=1)
    col_totals = cm.sum(axis=0)
    correct = int(np.trace(cm))
    total = int(cm.sum())
    wrong = total - correct
    accuracy = 100 * correct / total if total else 0.0
    precision = np.divide(np.diag(cm), col_totals, out=np.zeros(n, dtype=float), where=col_totals != 0)
    recall = np.divide(np.diag(cm), row_totals, out=np.zeros(n, dtype=float), where=row_totals != 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(n, dtype=float), where=(precision + recall) != 0)
    macro_f1 = 100 * float(f1.mean())
    weighted_f1 = 100 * float(np.average(f1, weights=row_totals)) if total else 0.0

    short_labels = {
        "Human Factors": "Human",
        "Road/Environmental Factors": "Road / Environment",
        "Unknown": "Unknown",
        "Vehicle Factors": "Vehicle",
    }
    names = [html.escape(short_labels.get(str(label), str(label))) for label in labels]
    headings = "".join(f'<th class="cm-head">{name}</th>' for name in names)
    rows = []
    for i, name in enumerate(names):
        cells = ""
        for j in range(n):
            share = cm[i, j] / row_totals[i] if row_totals[i] else 0
            if i == j:  # correct: blue, darker = higher share of the row
                bg = f"rgba(42,120,214,{0.14 + 0.62 * share:.2f})"
                fg = "#ffffff" if share > 0.55 else "#123a6b"
                cls = "cm-correct"
            else:       # wrong: warm tint, only visible when it matters
                bg = f"rgba(224,138,30,{min(0.10 + 1.2 * share, 0.55):.2f})" if cm[i, j] else "#f6f5f2"
                fg = "#6b4a12"
                cls = "cm-error"
            cells += (
                f'<td class="cm-cell {cls}" style="background:{bg};color:{fg}" '
                f'title="Actual: {html.escape(str(labels[i]))} | Predicted: {html.escape(str(labels[j]))}">'
                f'<strong>{cm[i, j]:,}</strong></td>'
            )
        rows.append(
            f'<tr><th class="cm-rowhead">{name}</th>{cells}'
            f'<td class="cm-stat"><strong>{recall[i] * 100:.1f}%</strong>'
            f'<small>{cm[i, i]:,} / {row_totals[i]:,} actual</small></td></tr>'
        )
    precision_cells = "".join(
        f'<td class="cm-stat"><strong>{precision[j] * 100:.1f}%</strong>'
        f'<small>{cm[j, j]:,} / {col_totals[j]:,} predicted</small></td>'
        for j in range(n)
    )
    matrix_html = f"""
    <html><head><style>
      * {{box-sizing:border-box}}
      body {{margin:0;font-family:'Plus Jakarta Sans',Arial,sans-serif;color:{TEXT};background:white}}
      .cm-wrap {{width:100%;overflow-x:auto;padding:4px 2px 12px}}
      .cm-title {{font-weight:800;font-size:16px;margin:4px 0 6px}}
      .cm-subtitle {{font-size:12px;color:{MUTED};margin-bottom:14px}}
      table {{width:100%;border-collapse:separate;border-spacing:3px;table-layout:fixed;min-width:490px}}
      th,td {{text-align:center;overflow-wrap:anywhere}}
      .cm-head {{font-size:11px;color:#4b4f55;font-weight:700;padding:8px 2px}}
      .cm-rowhead {{font-size:11px;color:#4b4f55;text-align:left;width:90px;padding:6px}}
      .cm-cell {{height:72px;border-radius:9px}}
      .cm-cell strong {{font-size:20px}}
      .cm-stat {{background:{BG_SOFT};border-radius:9px;padding:7px 3px;color:#1b6f66}}
      .cm-stat strong {{font-size:13px;display:block}}
      .cm-stat small {{font-size:10px;color:{MUTED};display:block;margin-top:5px}}
      .cm-axis {{font-size:12px;font-weight:700;text-align:center;color:#4b4f55}}
      .cm-legend {{font-size:11px;color:{MUTED};margin-top:10px}}
      .dot {{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:4px}}
      .cm-summary {{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px;margin-top:14px}}
      .cm-card {{border:1px solid {BORDER};border-radius:10px;padding:10px 6px;text-align:center;background:white}}
      .cm-card small {{font-size:10px;color:{MUTED};display:block}}
      .cm-card strong {{font-size:16px;display:block;margin-top:5px}}
    </style></head><body>
      <div class="cm-wrap">
        <div class="cm-title">{html.escape(str(model['name']))}</div>
        <div class="cm-subtitle">Actual classes in rows · Predicted classes in columns</div>
        <div class="cm-axis">Predicted cause →</div>
        <table aria-label="Confusion matrix with per-class recall and precision">
          <thead><tr><th class="cm-rowhead">Actual ↓</th>{headings}<th class="cm-head">Recall →</th></tr></thead>
          <tbody>{''.join(rows)}
            <tr><th class="cm-rowhead">Precision ↓</th>{precision_cells}<td></td></tr>
          </tbody>
        </table>
        <div class="cm-legend">
          <span class="dot" style="background:rgba(42,120,214,.6)"></span>Correct (diagonal, darker = more)
          &nbsp;&nbsp;<span class="dot" style="background:rgba(224,138,30,.45)"></span>Misclassified (orange)</div>
        <div class="cm-summary">
          <div class="cm-card"><small>Accuracy</small><strong>{accuracy:.1f}%</strong></div>
          <div class="cm-card"><small>Macro-F1</small><strong>{macro_f1:.1f}%</strong></div>
          <div class="cm-card"><small>Weighted-F1</small><strong>{weighted_f1:.1f}%</strong></div>
          <div class="cm-card"><small>Total samples</small><strong>{total:,}</strong></div>
          <div class="cm-card"><small>Correct predictions</small><strong>{correct:,}</strong></div>
          <div class="cm-card"><small>Misclassified</small><strong>{wrong:,}</strong></div>
        </div>
      </div>
    </body></html>"""
    with st.container(border=True):
        components.html(matrix_html, height=665, scrolling=True)
        st.caption("Recall reads across each actual-class row; precision reads down each predicted-class column. "
                   "Macro-F1 treats all classes equally, while Weighted-F1 accounts for class support.")

def show_classification_report(model):
    rows = [{"Cause Category": label, "Precision": model["report"][label]["precision"],
             "Recall": model["report"][label]["recall"], "F1-Score": model["report"][label]["f1"],
             "Support": model["report"][label]["support"]} for label in labels]
    report_df = pd.DataFrame(rows)
    styled = report_df.style.format({"Precision": "{:.3f}", "Recall": "{:.3f}", "F1-Score": "{:.3f}"}) \
        .background_gradient(subset=["Precision", "Recall", "F1-Score"], cmap="Blues")
    st.dataframe(styled, use_container_width=True, hide_index=True)

def get_xlmr_model(preprocessing, learning_rate):
    lr_token = "5e5" if learning_rate == "5e-05" else "3e5"
    matches = [m for m in xlmr_models if m.get("preprocessing") == preprocessing and lr_token in m["id"]]
    return matches[0] if matches else None

def show_preprocessing_difference(manglish_model, no_manglish_model):
    if not manglish_model or not no_manglish_model:
        st.warning("Missing model results for comparison.")
        return
    metrics = [("Accuracy", "Accuracy"), ("F1 (Weighted)", "Weighted-F1"), ("F1 (Macro)", "Macro-F1")]
    cols = st.columns(3)
    for col, (key, title) in zip(cols, metrics):
        m_score, nm_score = manglish_model["metrics"][key], no_manglish_model["metrics"][key]
        col.metric(title, f"{m_score:.2f}%", f"{m_score - nm_score:+.2f} pp")
    st.caption("Values show Manglish performance and the difference relative to No Manglish. Positive values favour Manglish.")

def show_feature_table(data, title, cmap="Blues"):
    section(title)
    if data.empty:
        st.info("Feature data is not available.")
        return
    numeric_cols = data.select_dtypes(include="number").columns.tolist()
    styled = data.style.background_gradient(subset=numeric_cols, cmap=cmap) if numeric_cols else data.style
    with st.container(border=True):
        st.dataframe(styled, use_container_width=True, hide_index=True, height=380)

# ============================================================
# HERO BANNER
# ============================================================

st.markdown(
    '<div class="hero">'
    '<h1>🚧 Road Accident Cause Insights</h1>'
    '<p>What do Malaysians say causes road accidents? This dashboard reads posts from social media '
    'and sorts them into likely causes, so trends are easy to spot.</p>'
    '<span class="pill">🐦 X (Twitter)</span><span class="pill">🤖 Reddit</span>'
    '<span class="pill">📘 Facebook</span><span class="pill">🇲🇾 Malay · English · Manglish</span>'
    '</div>',
    unsafe_allow_html=True,
)

# ============================================================
# FILTERS
# ============================================================

with st.form("dashboard_filters"):
    st.markdown("**🎯 Filter the results**")
    col1, col2 = st.columns(2)
    with col1:
        platform_options = sorted(df["platform"].dropna().unique().tolist())
        selected_platforms = st.multiselect("📱 Platform", options=platform_options, default=platform_options)
    with col2:
        category_options = sorted(df["cause_category"].dropna().unique().tolist())
        selected_categories = st.multiselect("⚠️ Cause category", options=category_options, default=category_options)
    st.form_submit_button("Apply Filters")

filtered_df = df[df["platform"].isin(selected_platforms) & df["cause_category"].isin(selected_categories)].copy()

# ============================================================
# MAIN TABS
# ============================================================

tab_home, tab_features, tab_models = st.tabs(["🏠 Home", "🔍 Textual Features & Data", "📊 Model Performance"])

# ============================================================
# TAB 1: HOME
# ============================================================

with tab_home:
    if filtered_df.empty:
        st.info("No posts match the selected filters.")
    else:
        top_cause = filtered_df["cause_category"].mode().iloc[0]
        top_share = 100 * (filtered_df["cause_category"] == top_cause).mean()

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Posts Analyzed", f"{len(filtered_df):,}")
        col2.metric("Platforms Covered", filtered_df["platform"].nunique())
        col3.metric("Top Cause", top_cause)
        col4.metric("Share of Top Cause", f"{top_share:.1f}%")

        st.markdown(
            f'<div class="insight">💡 <b>Quick read:</b> Most posts point to <b>{html.escape(str(top_cause))}</b> '
            f'({top_share:.1f}% of the {len(filtered_df):,} posts shown).</div>',
            unsafe_allow_html=True,
        )

        chart_col1, chart_col2 = st.columns([1.5, 1])

        with chart_col1:
            section("📊 Cause Category Distribution", "How many posts fall under each cause.")
            counts = filtered_df["cause_category"].value_counts().reset_index()
            counts.columns = ["Cause Category", "Count"]
            fig = px.bar(
                counts, x="Count", y="Cause Category", color="Cause Category", text="Count",
                orientation="h", template="plotly_white", color_discrete_map=CAUSE_COLORS,
            )
            fig.update_layout(showlegend=False, yaxis={"categoryorder": "total ascending", "title": ""},
                              xaxis_title="Number of posts", margin=dict(l=0, r=10, t=10, b=0))
            fig.update_traces(marker_line_width=0, textposition="outside", texttemplate="%{text:,}",
                              hovertemplate="<b>%{y}</b><br>Posts: %{x:,}<extra></extra>")
            fig.update_xaxes(showgrid=True, gridcolor="#eeece8")
            style_fig(fig, 380)
            with st.container(border=True):
                st.plotly_chart(fig, use_container_width=True)

        with chart_col2:
            section("📱 Platform Share", "Where the posts came from.")
            platform_counts = filtered_df["platform"].value_counts().reset_index()
            platform_counts.columns = ["Platform", "Count"]
            fig = px.pie(platform_counts, names="Platform", values="Count", hole=0.58,
                         color_discrete_sequence=SERIES_COLORS)
            fig.update_traces(textinfo="percent", marker=dict(line=dict(color="white", width=3)),
                              hovertemplate="<b>%{label}</b><br>Posts: %{value:,}<extra></extra>")
            fig.update_layout(margin=dict(t=10, b=10, l=0, r=0), legend=dict(orientation="h", y=-0.08))
            style_fig(fig, 380)
            with st.container(border=True):
                st.plotly_chart(fig, use_container_width=True)

    section("📝 Confirmed Accident Feed",
            "A scrolling sample of real posts. Hover over the cards to pause.")

    confirmed_df = filtered_df[filtered_df["cause_category"] != "Unknown"]
    sample_size = min(15, len(confirmed_df))

    if sample_size > 0:
        sample_df = confirmed_df.sample(n=sample_size, random_state=42)
        emojis = {"X": "🐦", "X/Twitter": "🐦", "Twitter": "🐦", "Reddit": "🤖", "Facebook": "📘"}
        cards_html = ""

        for _, row in sample_df.iterrows():
            platform, cause = str(row.get("platform", "Unknown")), str(row.get("cause_category", "Unknown"))
            title, content = str(row.get("post_title", "")), str(row.get("text_content", ""))
            if title.lower() in ("nan", "none"):
                title = ""
            emoji = emojis.get(platform, "💬")
            bg, fg = CAUSE_BADGE.get(cause, ("#eceef0", "#555a60"))
            accent = CAUSE_COLORS.get(cause, "#9aa0a6")
            cards_html += f"""
            <div class="post-card" style="border-top:4px solid {accent}">
                <div class="post-header">
                    <b>{emoji} {html.escape(platform)}</b>
                    <span class="badge" style="background:{bg};color:{fg}">{html.escape(cause)}</span>
                </div>
                <div class="post-title">{html.escape(title[:90])}</div>
                <div class="post-content">{html.escape(content[:250])}{'...' if len(content) > 250 else ''}</div>
            </div>
            """

        carousel_html = f"""
        <html>
        <head>
        <style>
        body {{ margin: 0; font-family: 'Plus Jakarta Sans', Arial, sans-serif; background: transparent; }}
        .carousel-wrapper {{
            width: 100%; overflow: hidden;
            -webkit-mask-image: linear-gradient(to right, transparent, black 3%, black 97%, transparent);
            mask-image: linear-gradient(to right, transparent, black 3%, black 97%, transparent);
            padding: 15px 0;
        }}
        .track {{ display: flex; gap: 22px; width: max-content; animation: scroll 55s linear infinite; padding-left: 22px; }}
        .track:hover {{ animation-play-state: paused; }}
        .post-card {{
            background: white; border: 1px solid {BORDER}; border-radius: 16px; padding: 22px; width: 370px; flex-shrink: 0;
            box-shadow: 0 2px 6px rgba(20,20,20,0.05);
            transition: transform 0.2s ease, box-shadow 0.2s ease; cursor: default;
        }}
        .post-card:hover {{ transform: translateY(-4px); box-shadow: 0 12px 22px -10px rgba(42,120,214,0.35); }}
        .post-header {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 14px; font-size: 14px; color: {TEXT}; }}
        .badge {{ padding: 5px 12px; border-radius: 20px; font-size: 11px; font-weight: 700; letter-spacing: 0.04em; }}
        .post-title {{ font-weight: 700; color: {TEXT}; margin-bottom: 10px; font-size: 15px; line-height: 1.4; }}
        .post-content {{ color: #4b4f55; line-height: 1.6; font-size: 14px; display: -webkit-box; -webkit-line-clamp: 4; -webkit-box-orient: vertical; overflow: hidden; }}
        @keyframes scroll {{ from {{ transform: translateX(0); }} to {{ transform: translateX(calc(-50% - 11px)); }} }}
        </style>
        </head>
        <body>
            <div class="carousel-wrapper">
                <div class="track">
                    {cards_html}
                    {cards_html}
                </div>
            </div>
        </body>
        </html>
        """
        components.html(carousel_html, height=330, scrolling=False)
    else:
        st.info("No confirmed accident posts available.")

# ============================================================
# TAB 2: TEXTUAL FEATURES & DATA
# ============================================================

with tab_features:
    section("🛠️ Preprocessing Impact (Objective 2)",
            "How many posts needed Manglish clean-up before the models could read them.")
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Records Changed by Normalization", "68.25%", "11,022 of 16,150 records", delta_color="normal")
    with col2:
        st.metric("Records Unchanged", "31.75%", "5,128 of 16,150 records", delta_color="off")

    section("🔄 Manglish Normalization Examples",
            "Informal Malay + English text (left) is turned into standard wording (right).")

    if df_norm is not None and not df_norm.empty:
        changed_df = df_norm[df_norm["normalization_changed"] == True].copy()
        changed_df["cleaned_text"] = changed_df["cleaned_text"].astype(str).str.strip()
        unique_df = changed_df.drop_duplicates(subset=["cleaned_text"])
        display_df = unique_df[["cleaned_text", "normalized_text"]].rename(columns={
            "cleaned_text": "Before Normalization (Manglish)",
            "normalized_text": "After Normalization (Standardized)",
        })
        top_examples = display_df.head(10).to_dict(orient="records")
    else:
        top_examples = [
            {"Before Normalization (Manglish)": "accident sbb break tak function", "After Normalization (Standardized)": "kemalangan sebab brek tidak berfungsi"},
            {"Before Normalization (Manglish)": "tayar burst kat highway lepastu jam teruk", "After Normalization (Standardized)": "tayar pecah di lebuh raya lepas itu sesak teruk"},
            {"Before Normalization (Manglish)": "dia drive mmg laju gila mcm nak fly", "After Normalization (Standardized)": "dia pandu memang laju sangat macam hendak terbang"},
            {"Before Normalization (Manglish)": "traffic light merah dia still jalan", "After Normalization (Standardized)": "lampu isyarat merah dia masih jalan"},
            {"Before Normalization (Manglish)": "moto parking tepi jalan kena langgar dgn car", "After Normalization (Standardized)": "motosikal letak kenderaan di tepi jalan kena langgar dengan kereta"},
            {"Before Normalization (Manglish)": "lorry tu overload then block the whole road", "After Normalization (Standardized)": "lori itu muatan berlebihan kemudian sekat seluruh jalan"},
            {"Before Normalization (Manglish)": "bawak kereta langgar divider", "After Normalization (Standardized)": "bawa kereta melanggar pembahagi jalan"},
            {"Before Normalization (Manglish)": "takdan nk elak motor tu laju sgt", "After Normalization (Standardized)": "tidak sempat hendak elak motosikal itu laju sangat"},
        ]
        display_df = pd.DataFrame(top_examples)

    table_html = ("<table class='manglish-table'><thead><tr><th>❌ Before (Mixed Manglish)</th>"
                  "<th>✅ After (Standardized)</th></tr></thead><tbody>")
    for row in top_examples:
        before = str(row["Before Normalization (Manglish)"])
        after = str(row["After Normalization (Standardized)"])
        table_html += f"<tr><td>{html.escape(before)}</td><td>{html.escape(after)}</td></tr>"
    table_html += "</tbody></table>"
    st.markdown(table_html, unsafe_allow_html=True)

    if df_norm is not None and not df_norm.empty and len(display_df) > 10:
        with st.expander("View Full Normalization Log"):
            st.dataframe(display_df.iloc[10:], use_container_width=True, hide_index=True)

    section("📊 Dataset Distribution Overview", "How the labelled data is spread across causes and platforms.")
    col1, col2 = st.columns(2)
    with col1:
        show_feature_table(feature_data["platform_counts"], "📱 Class Counts by Platform")
    with col2:
        show_feature_table(feature_data["class_counts"], "🏷️ Overall Class Counts")

    section("🔠 Extracted Textual Features (Manglish Content)", "Words that most strongly signal each cause.")
    col1, col2 = st.columns(2)
    with col1:
        show_feature_table(feature_data["keywords"], "🔑 Top Keywords per Class", "Greens")
    with col2:
        show_feature_table(feature_data["tfidf"], "📈 Top TF-IDF Terms per Class", "Greens")

# ============================================================
# TAB 3: MODEL PERFORMANCE
# ============================================================

with tab_models:
    section("🏆 Best Performing Model Overall", "Chosen by test accuracy.")
    with st.container(border=True):
        col1, col2 = st.columns([1, 2])
        with col1:
            st.markdown(f"<h3 style='color:{PRIMARY}; margin-top:0;'>{best_overall['name']}</h3>", unsafe_allow_html=True)
            st.caption(f"Family: {best_overall['family']} | Preprocessing: {best_overall.get('preprocessing', 'N/A')}")
            m1, m2 = st.columns(2)
            m1.metric("Accuracy", f"{best_overall['metrics']['Accuracy']:.2f}%")
            m2.metric("Weighted-F1", f"{best_overall['metrics']['F1 (Weighted)']:.2f}%")
            m3, m4 = st.columns(2)
            m3.metric("Macro-F1", f"{best_overall['metrics']['F1 (Macro)']:.2f}%")
            m4.metric("Recall", f"{best_overall['metrics']['Recall (Weighted)']:.2f}%")
        with col2:
            st.markdown("**📊 Per-Class Breakdown**")
            show_classification_report(best_overall)

    st.caption("Macro-F1 should also be considered because the dataset contains imbalanced classes.")

    comparison_view = st.radio(
        "Select Comparison View",
        ["Random Forest Comparison", "Deep Learning Comparison", "Manglish vs No Manglish", "All Models Benchmark"],
        horizontal=True,
    )
    st.markdown("<hr>", unsafe_allow_html=True)

    if comparison_view == "Random Forest Comparison":
        section("🌲 Random Forest: Baseline and Tuned Models")
        show_comparison(rf_models)
        section("🔍 Detailed Analysis")
        selected_rf = st.selectbox("Select Random Forest Model for Matrix & Report", [m["name"] for m in rf_models])
        chosen_rf = next(m for m in rf_models if m["name"] == selected_rf)
        col1, col2 = st.columns([1, 1])
        with col1:
            show_confusion_matrix(chosen_rf)
        with col2:
            with st.container(border=True):
                st.markdown("**📊 Classification Report**")
                show_classification_report(chosen_rf)
                if "hyperparameters" in chosen_rf:
                    st.markdown("**⚙️ Hyperparameters**")
                    st.json(chosen_rf["hyperparameters"])

    elif comparison_view == "Deep Learning Comparison":
        section("🧠 XLM-RoBERTa Hyperparameter Comparison",
                "Four experiments: learning rates 3e-05 and 5e-05, with and without Manglish normalization.")
        show_comparison(xlmr_models)
        section("⚙️ Hyperparameter Settings")
        hyperparameter_rows = [{"Model": model["name"], "Preprocessing": model.get("preprocessing", "N/A"),
                                "Learning Rate": "5e-05" if "5e5" in model["id"] else "3e-05",
                                "Epochs": 6, "Batch Size": 16, "Gradient Accumulation": 8,
                                "Effective Batch Size": 128} for model in xlmr_models]
        with st.container(border=True):
            st.dataframe(pd.DataFrame(hyperparameter_rows), use_container_width=True, hide_index=True)
        section("🔍 Detailed Confusion Matrices")
        preprocessing_choice = st.radio("Select Preprocessing Variant", ["Manglish", "No Manglish"],
                                        horizontal=True, key="xlmr_preprocessing")
        model_3e5 = get_xlmr_model(preprocessing_choice, "3e-05")
        model_5e5 = get_xlmr_model(preprocessing_choice, "5e-05")
        col1, col2 = st.columns(2)
        with col1:
            if model_3e5: show_confusion_matrix(model_3e5)
        with col2:
            if model_5e5: show_confusion_matrix(model_5e5)

    elif comparison_view == "Manglish vs No Manglish":
        section("🛠️ Manglish Normalization Impact",
                "Same model settings, with and without Manglish normalization.")
        model_family = st.radio("Choose Model Family", ["Random Forest", "XLM-RoBERTa"], horizontal=True)

        if model_family == "Random Forest":
            tuned_models = [m for m in rf_models if "Tuned" in m["name"]]
            show_comparison(tuned_models)
            manglish_rf = next((m for m in tuned_models if m.get("preprocessing") == "Manglish"), None)
            no_manglish_rf = next((m for m in tuned_models if m.get("preprocessing") == "No Manglish"), None)
            section("📈 Performance Difference")
            show_preprocessing_difference(manglish_rf, no_manglish_rf)
            section("🔍 Detailed Analysis")
            selected_rf = st.selectbox("Select Model Matrix", [m["name"] for m in tuned_models])
            chosen_rf = next(m for m in tuned_models if m["name"] == selected_rf)
            col1, col2 = st.columns(2)
            with col1:
                show_confusion_matrix(chosen_rf)
            with col2:
                with st.container(border=True):
                    st.markdown("**📊 Classification Report**")
                    show_classification_report(chosen_rf)
        else:
            learning_rate = st.selectbox("Select Learning Rate", ["5e-05", "3e-05"])
            manglish_model = get_xlmr_model("Manglish", learning_rate)
            no_manglish_model = get_xlmr_model("No Manglish", learning_rate)
            selected_models = [m for m in [manglish_model, no_manglish_model] if m is not None]
            show_comparison(selected_models)
            section("📈 Performance Difference")
            show_preprocessing_difference(manglish_model, no_manglish_model)
            section("🔍 Confusion Matrix Comparison")
            col1, col2 = st.columns(2)
            with col1:
                if manglish_model: show_confusion_matrix(manglish_model)
            with col2:
                if no_manglish_model: show_confusion_matrix(no_manglish_model)
            section("📊 Classification Reports")
            col1, col2 = st.columns(2)
            with col1:
                if manglish_model:
                    with st.container(border=True): show_classification_report(manglish_model)
            with col2:
                if no_manglish_model:
                    with st.container(border=True): show_classification_report(no_manglish_model)

    else:
        section("🏆 Overall Benchmark: Random Forest vs XLM-RoBERTa")
        show_comparison(all_models)
        section("🥇 Best Model by Evaluation Metric")
        metric_names = ["Accuracy", "Precision (Weighted)", "Recall (Weighted)", "F1 (Macro)", "F1 (Weighted)"]
        best_rows = []
        for metric in metric_names:
            winner = max(all_models, key=lambda m: m["metrics"][metric])
            best_rows.append({"Metric": metric, "Best Model": winner["name"], "Score (%)": winner["metrics"][metric]})
        with st.container(border=True):
            st.dataframe(pd.DataFrame(best_rows).style.format({"Score (%)": "{:.2f}%"}),
                         use_container_width=True, hide_index=True)
        section("🔍 Deep Dive: Any Model")
        selected_model = st.selectbox("Select Model to Inspect", [m["name"] for m in all_models])
        chosen_model = next(m for m in all_models if m["name"] == selected_model)
        col1, col2 = st.columns([1.2, 1])
        with col1:
            show_confusion_matrix(chosen_model)
        with col2:
            with st.container(border=True):
                st.markdown("**📊 Per-Class Performance**")
                show_classification_report(chosen_model)
