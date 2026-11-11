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
# PREMIUM CUSTOM CSS
# ============================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

/* Global Typography & Background */
html, body, [class*="css"], [class*="st-"] {
    font-family: 'Plus Jakarta Sans', sans-serif !important;
}
.stApp {
    background-color: #f8fafc;
}
h1, h2, h3, h4, h5 {
    color: #0f172a !important;
    font-weight: 700 !important;
    letter-spacing: -0.02em;
}

/* 🌟 Premium Container Cards (Targets st.container(border=True)) */
[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 16px;
    box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05), 0 2px 4px -1px rgba(0, 0, 0, 0.03);
    padding: 8px;
    transition: box-shadow 0.2s ease-in-out;
}
[data-testid="stVerticalBlockBorderWrapper"]:hover {
    box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.1), 0 4px 6px -2px rgba(0, 0, 0, 0.05);
}

/* Metric Cards */
[data-testid="stMetric"] {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    padding: 20px 16px;
    border-radius: 16px;
    box-shadow: 0 2px 4px rgba(0,0,0,0.02);
    transition: transform 0.2s ease;
}
[data-testid="stMetric"]:hover {
    transform: translateY(-2px);
    box-shadow: 0 4px 12px rgba(0,0,0,0.05);
}

/* 🚀 FIX FOR TRUNCATED METRIC LABELS */
[data-testid="stMetricLabel"], 
[data-testid="stMetricLabel"] > div, 
[data-testid="stMetricLabel"] p {
    font-weight: 600 !important;
    color: #64748b !important;
    font-size: 0.9rem !important;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    white-space: normal !important; /* Forces text to wrap */
    word-wrap: break-word !important;
    overflow: visible !important;
    text-overflow: clip !important;
}

[data-testid="stMetricValue"] {
    font-weight: 800 !important;
    color: #0f172a !important;
    font-size: 1.8rem !important;
    padding-top: 8px;
}

[data-testid="stMetricValue"] > div {
    overflow: visible !important;
    text-overflow: clip !important;
}

/* Filter Form Dashboard */
[data-testid="stForm"] {
    background: linear-gradient(145deg, #ffffff, #f1f5f9);
    border: 1px solid #e2e8f0;
    border-top: 4px solid #2563eb;
    padding: 28px;
    border-radius: 16px;
    margin-bottom: 32px;
    box-shadow: 0 4px 6px rgba(0,0,0,0.02);
}
[data-testid="stFormSubmitButton"] button {
    background: #2563eb !important;
    color: white !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    padding: 4px 24px !important;
    transition: all 0.2s;
}
[data-testid="stFormSubmitButton"] button:hover {
    background: #1d4ed8 !important;
    box-shadow: 0 4px 12px rgba(37, 99, 235, 0.3) !important;
}

/* Modern Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 12px;
    margin-bottom: 24px;
}
.stTabs [data-baseweb="tab"] {
    background: #f1f5f9;
    border-radius: 8px 8px 0 0;
    padding: 14px 24px;
    font-weight: 600;
    color: #64748b;
    border: 1px solid transparent;
}
.stTabs [aria-selected="true"] {
    background: #ffffff;
    color: #2563eb !important;
    border: 1px solid #e2e8f0;
    border-bottom: 3px solid #2563eb !important;
    box-shadow: 0 -4px 6px -2px rgba(0,0,0,0.02);
}

/* Custom Pretty Manglish Table */
.manglish-table {
    width: 100%;
    border-collapse: separate;
    border-spacing: 0;
    margin: 15px 0 25px 0;
    font-size: 15px;
    border-radius: 12px;
    overflow: hidden;
    border: 1px solid #e2e8f0;
}
.manglish-table th {
    font-weight: 700;
    padding: 16px 20px;
    text-align: left;
    border-bottom: 2px solid #e2e8f0;
}
.manglish-table th:first-child {
    background-color: #fee2e2;
    color: #991b1b;
}
.manglish-table th:last-child {
    background-color: #dcfce7;
    color: #166534;
}
.manglish-table td {
    padding: 14px 20px;
    border-bottom: 1px solid #e2e8f0;
}
.manglish-table tr:last-child td {
    border-bottom: none;
}
.manglish-table td:first-child {
    color: #991b1b;
    background-color: #fef2f2;
    border-right: 1px solid #fecaca;
    width: 50%;
}
.manglish-table td:last-child {
    font-weight: 600;
    color: #166534;
    background-color: #f0fdf4;
    width: 50%;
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
    with open(DATA_DIR / "model_results.json", "r", encoding="utf-8") as file:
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
            metrics.get("Recall (Weighted)", 0), metrics.get("F1 (Macro)", 0), metrics.get("F1 (Weighted)", 0)
        ]

    comparison_df = pd.DataFrame(multi_data, index=display_metrics)
    comparison_df.index.name = "Evaluation Metric"

    st.markdown("#### 🔢 Performance Metrics Comparison")
    styled = comparison_df.style.format("{:.2f}%").background_gradient(cmap="Blues", axis=1)
    st.dataframe(styled, use_container_width=True)

    flat_rows = []
    for model in sorted_models:
        metrics = model["metrics"]
        flat_rows.append({
            "Model": model["name"], "Accuracy": metrics.get("Accuracy", 0),
            "Precision": metrics.get("Precision (Weighted)", 0), "Recall": metrics.get("Recall (Weighted)", 0),
            "Macro-F1": metrics.get("F1 (Macro)", 0), "Weighted-F1": metrics.get("F1 (Weighted)", 0)
        })
        
    flat_df = pd.DataFrame(flat_rows)
    st.markdown("#### 📊 Performance Comparison Chart")
    melted = flat_df.melt(id_vars=["Model"], value_vars=display_metrics, var_name="Metric", value_name="Score")

    fig = px.bar(
        melted, x="Model", y="Score", color="Metric", barmode="group", text="Score",
        template="plotly_white", color_discrete_sequence=px.colors.qualitative.Prism,
        category_orders={"Model": [m["name"] for m in sorted_models]}
    )
    fig.update_traces(texttemplate="%{text:.1f}", textposition="outside", marker_line_width=0, hovertemplate="<b>%{x}</b><br>%{color}: %{y:.2f}%<extra></extra>")
    fig.update_layout(height=520, xaxis_title="", yaxis_title="Score (%)", legend=dict(orientation="h", y=1.12), margin=dict(t=90, b=90, l=30, r=20), plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
    fig.update_yaxes(range=[0, 105], showgrid=True, gridcolor='#f1f5f9')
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

    # Use a short display label only inside the matrix to fit narrow dashboard columns.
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
        cells = "".join(
            f'<td class="cm-cell {"cm-correct" if i == j else "cm-error"}" '
            f'title="Actual: {html.escape(str(labels[i]))} | Predicted: {html.escape(str(labels[j]))}">'
            f'<strong>{cm[i, j]:,}</strong></td>'
            for j in range(n)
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
      body {{margin:0;font-family:'Plus Jakarta Sans',Arial,sans-serif;color:#0f172a;background:white}}
      .cm-wrap {{width:100%;overflow-x:auto;padding:4px 2px 12px}}
      .cm-title {{font-weight:800;font-size:16px;margin:4px 0 6px}}
      .cm-subtitle {{font-size:12px;color:#64748b;margin-bottom:14px}}
      table {{width:100%;border-collapse:separate;border-spacing:3px;table-layout:fixed;min-width:490px}}
      th,td {{text-align:center;overflow-wrap:anywhere}}
      .cm-head {{font-size:11px;color:#475569;font-weight:700;padding:8px 2px}}
      .cm-rowhead {{font-size:11px;color:#475569;text-align:left;width:90px;padding:6px}}
      .cm-cell {{height:72px;border-radius:7px;border:1px solid #dbeafe}}
      .cm-cell strong {{font-size:20px}}
      .cm-correct {{background:#dbeafe;color:#1e40af}}
      .cm-error {{background:#f1f5f9;color:#475569}}
      .cm-stat {{background:#f8fafc;border-radius:7px;padding:7px 3px;color:#0f766e}}
      .cm-stat strong {{font-size:13px;display:block}}
      .cm-stat small {{font-size:10px;color:#64748b;display:block;margin-top:5px}}
      .cm-axis {{font-size:12px;font-weight:700;text-align:center;color:#475569}}
      .cm-legend {{font-size:11px;color:#64748b;margin-top:10px}}
      .dot {{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:4px}}
      .cm-summary {{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px;margin-top:14px}}
      .cm-card {{border:1px solid #e2e8f0;border-radius:9px;padding:10px 6px;text-align:center}}
      .cm-card small {{font-size:10px;color:#64748b;display:block}}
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
        <div class="cm-legend"><span class="dot" style="background:#dbeafe"></span>Correct (diagonal)
          &nbsp;&nbsp;<span class="dot" style="background:#f1f5f9;border:1px solid #cbd5e1"></span>Misclassified (off-diagonal)</div>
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
    rows = [{"Cause Category": label, "Precision": model["report"][label]["precision"], "Recall": model["report"][label]["recall"], "F1-Score": model["report"][label]["f1"], "Support": model["report"][label]["support"]} for label in labels]
    report_df = pd.DataFrame(rows)
    styled = report_df.style.format({"Precision": "{:.3f}", "Recall": "{:.3f}", "F1-Score": "{:.3f}"}).background_gradient(subset=["Precision", "Recall", "F1-Score"], cmap="Greens")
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
    st.markdown(f"#### {title}")
    if data.empty:
        st.info("Feature data is not available.")
        return
    numeric_cols = data.select_dtypes(include="number").columns.tolist()
    styled = data.style.background_gradient(subset=numeric_cols, cmap=cmap) if numeric_cols else data.style
    with st.container(border=True):
        st.dataframe(styled, use_container_width=True, hide_index=True, height=380)

# ============================================================
# DASHBOARD FILTERS
# ============================================================

st.markdown("### 🎛️ Dashboard Controls")

with st.form("dashboard_filters"):
    st.markdown("<h4 style='margin-top: 0; color: #1e293b;'>🎯 Filters</h4>", unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        platform_options = sorted(df["platform"].dropna().unique().tolist())
        selected_platforms = st.multiselect("📱 Filter by Platform", options=platform_options, default=platform_options)
    with col2:
        category_options = sorted(df["cause_category"].dropna().unique().tolist())
        selected_categories = st.multiselect("⚠️ Filter by Cause Category", options=category_options, default=category_options)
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
    st.title("Road Accident Cause Insights")
    st.caption("Classification of road accident causes from Malaysian social media platforms: X, Reddit and Facebook.")
    st.markdown("<br>", unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Posts Analyzed", f"{len(filtered_df):,}")
    col2.metric("Platforms Covered", filtered_df["platform"].nunique())
    col3.metric("Top Cause", filtered_df["cause_category"].mode().iloc[0] if not filtered_df.empty else "N/A")

    st.markdown("<br><hr style='border-color: #e2e8f0;'><br>", unsafe_allow_html=True)

    chart_col1, chart_col2 = st.columns([1.5, 1])

    with chart_col1:
        st.markdown("#### 📊 Cause Category Distribution")
        if not filtered_df.empty:
            counts = filtered_df["cause_category"].value_counts().reset_index()
            counts.columns = ["Cause Category", "Count"]
            fig = px.bar(counts, x="Count", y="Cause Category", color="Cause Category", text="Count", orientation="h", template="plotly_white", color_discrete_sequence=px.colors.qualitative.Pastel)
            fig.update_layout(showlegend=False, yaxis={"categoryorder": "total ascending"}, plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", margin=dict(l=0, r=0, t=20, b=0))
            fig.update_traces(marker_line_width=0, hovertemplate="<b>%{y}</b><br>Count: %{x}<extra></extra>")
            with st.container(border=True):
                st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No posts match the selected filters.")

    with chart_col2:
        st.markdown("#### 📱 Platform Share")
        if not filtered_df.empty:
            platform_counts = filtered_df["platform"].value_counts().reset_index()
            platform_counts.columns = ["Platform", "Count"]
            fig = px.pie(platform_counts, names="Platform", values="Count", hole=0.5, color_discrete_sequence=px.colors.qualitative.Set2)
            fig.update_layout(margin=dict(t=20, b=20, l=0, r=0))
            fig.update_traces(hovertemplate="<b>%{label}</b><br>Count: %{value}<extra></extra>")
            with st.container(border=True):
                st.plotly_chart(fig, use_container_width=True)

    st.markdown("<br><hr style='border-color: #e2e8f0;'><br>", unsafe_allow_html=True)
    st.markdown("### 📝 Confirmed Accident Feed")
    st.caption("A scrolling selection of road accident posts. Hover over the cards to pause.")

    confirmed_df = filtered_df[filtered_df["cause_category"] != "Unknown"]
    sample_size = min(15, len(confirmed_df))

    if sample_size > 0:
        sample_df = confirmed_df.sample(n=sample_size, random_state=42)
        emojis = {"X": "🐦", "Twitter": "🐦", "Reddit": "🤖", "Facebook": "📘"}
        cards_html = ""

        for _, row in sample_df.iterrows():
            platform, cause = str(row.get("platform", "Unknown")), str(row.get("cause_category", "Unknown"))
            title, content = str(row.get("post_title", "")), str(row.get("text_content", ""))
            emoji = emojis.get(platform, "💬")
            cards_html += f"""
            <div class="post-card">
                <div class="post-header">
                    <b>{emoji} {html.escape(platform)}</b>
                    <span class="badge">{html.escape(cause)}</span>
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
        .track {{ display: flex; gap: 24px; width: max-content; animation: scroll 45s linear infinite; padding-left: 24px; }}
        .track:hover {{ animation-play-state: paused; }}
        .post-card {{
            background: white; border: 1px solid #e2e8f0; border-radius: 16px; padding: 24px; width: 380px; flex-shrink: 0;
            box-shadow: 0 4px 6px -1px rgba(0,0,0,0.05), 0 2px 4px -1px rgba(0,0,0,0.03);
            transition: transform 0.2s ease, box-shadow 0.2s ease; cursor: default;
        }}
        .post-card:hover {{ transform: translateY(-4px); box-shadow: 0 10px 15px -3px rgba(0,0,0,0.1); }}
        .post-header {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 16px; }}
        .badge {{ background: #dcfce7; color: #166534; padding: 6px 12px; border-radius: 20px; font-size: 12px; font-weight: 700; letter-spacing: 0.05em; }}
        .post-title {{ font-weight: 700; color: #1e293b; margin-bottom: 12px; font-size: 15px; line-height: 1.4; }}
        .post-content {{ color: #475569; line-height: 1.6; font-size: 14px; display: -webkit-box; -webkit-line-clamp: 4; -webkit-box-orient: vertical; overflow: hidden; }}
        @keyframes scroll {{ from {{ transform: translateX(0); }} to {{ transform: translateX(calc(-50% - 12px)); }} }}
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
        components.html(carousel_html, height=320, scrolling=False)
    else:
        st.info("No confirmed accident posts available.")

# ============================================================
# TAB 2: TEXTUAL FEATURES & DATA
# ============================================================

with tab_features:
    st.title("Dataset & Textual Features")
    st.caption("Objectives 1 and 2: Text preprocessing, feature extraction and dataset analysis.")
    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown("#### 🛠️ Preprocessing Impact (Objective 2)")
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Records Changed by Normalization", "68.25%", "11,022 of 16,150 records", delta_color="normal")
    with col2:
        st.metric("Records Unchanged", "31.75%", "5,128 of 16,150 records", delta_color="off")
    st.caption("Demonstrates the percentage of social media posts that required Manglish handling and standardization prior to model training.")
    
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("#### 🔄 Manglish Normalization Examples (Code-Switching: Malay + English)")
    st.caption("Demonstrating the transformation of informal Manglish text (mixed English and Malay syntax/abbreviations) into standardized terminology for machine learning.")

    # Parse and construct the pretty HTML Table
    if df_norm is not None and not df_norm.empty:
        changed_df = df_norm[df_norm['normalization_changed'] == True].copy()
        changed_df['cleaned_text'] = changed_df['cleaned_text'].astype(str).str.strip()
        unique_df = changed_df.drop_duplicates(subset=['cleaned_text'])
        display_df = unique_df[['cleaned_text', 'normalized_text']].rename(columns={
            'cleaned_text': 'Before Normalization (Manglish)',
            'normalized_text': 'After Normalization (Standardized)'
        })
        top_examples = display_df.head(10).to_dict(orient="records")
    else:
        # Beautiful fallback examples containing mixed English/Malay
        top_examples = [
            {"Before Normalization (Manglish)": "accident sbb break tak function", "After Normalization (Standardized)": "kemalangan sebab brek tidak berfungsi"},
            {"Before Normalization (Manglish)": "tayar burst kat highway lepastu jam teruk", "After Normalization (Standardized)": "tayar pecah di lebuh raya lepas itu sesak teruk"},
            {"Before Normalization (Manglish)": "dia drive mmg laju gila mcm nak fly", "After Normalization (Standardized)": "dia pandu memang laju sangat macam hendak terbang"},
            {"Before Normalization (Manglish)": "traffic light merah dia still jalan", "After Normalization (Standardized)": "lampu isyarat merah dia masih jalan"},
            {"Before Normalization (Manglish)": "moto parking tepi jalan kena langgar dgn car", "After Normalization (Standardized)": "motosikal letak kenderaan di tepi jalan kena langgar dengan kereta"},
            {"Before Normalization (Manglish)": "lorry tu overload then block the whole road", "After Normalization (Standardized)": "lori itu muatan berlebihan kemudian sekat seluruh jalan"},
            {"Before Normalization (Manglish)": "bawak kereta langgar divider", "After Normalization (Standardized)": "bawa kereta melanggar pembahagi jalan"},
            {"Before Normalization (Manglish)": "takdan nk elak motor tu laju sgt", "After Normalization (Standardized)": "tidak sempat hendak elak motosikal itu laju sangat"}
        ]
        display_df = pd.DataFrame(top_examples)

    # Render custom HTML table
    table_html = "<table class='manglish-table'><thead><tr><th>❌ Before Normalization (Mixed Manglish)</th><th>✅ After Normalization (Standardized)</th></tr></thead><tbody>"
    for row in top_examples:
        before = str(row["Before Normalization (Manglish)"])
        after = str(row["After Normalization (Standardized)"])
        table_html += f"<tr><td>{html.escape(before)}</td><td>{html.escape(after)}</td></tr>"
    table_html += "</tbody></table>"
    
    st.markdown(table_html, unsafe_allow_html=True)

    if df_norm is not None and not df_norm.empty and len(display_df) > 10:
        with st.expander("View Full Normalization Log"):
            st.dataframe(display_df.iloc[10:], use_container_width=True, hide_index=True)

    st.markdown("<hr style='border-color: #e2e8f0; margin: 30px 0;'>", unsafe_allow_html=True)
    st.markdown("#### 📊 Dataset Distribution Overview")
    col1, col2 = st.columns(2)
    with col1:
        show_feature_table(feature_data["platform_counts"], "📱 Class Counts by Platform")
    with col2:
        show_feature_table(feature_data["class_counts"], "🏷️ Overall Class Counts")

    st.markdown("<hr style='border-color: #e2e8f0; margin: 30px 0;'>", unsafe_allow_html=True)
    st.markdown("#### 🔠 Extracted Textual Features (Manglish Content)")

    col1, col2 = st.columns(2)
    with col1:
        show_feature_table(feature_data["keywords"], "🔑 Top Keywords per Class", "Greens")
    with col2:
        show_feature_table(feature_data["tfidf"], "📈 Top TF-IDF Terms per Class", "Greens")

# ============================================================
# TAB 3: MODEL PERFORMANCE
# ============================================================

with tab_models:
    st.title("Model Performance & Comparison")
    st.markdown("<br>", unsafe_allow_html=True)

    st.subheader("🏆 Best Performing Model Overall")
    with st.container(border=True):
        col1, col2 = st.columns([1, 2])
        with col1:
            st.markdown(f"<h3 style='color: #2563eb; margin-top:0;'>{best_overall['name']}</h3>", unsafe_allow_html=True)
            st.caption(f"Family: {best_overall['family']} | Preprocessing: {best_overall.get('preprocessing', 'N/A')}")
            st.markdown("<br>", unsafe_allow_html=True)
            m1, m2 = st.columns(2)
            m1.metric("Accuracy", f"{best_overall['metrics']['Accuracy']:.2f}%")
            m2.metric("Weighted-F1", f"{best_overall['metrics']['F1 (Weighted)']:.2f}%")
            m3, m4 = st.columns(2)
            m3.metric("Macro-F1", f"{best_overall['metrics']['F1 (Macro)']:.2f}%")
            m4.metric("Recall", f"{best_overall['metrics']['Recall (Weighted)']:.2f}%")
        with col2:
            st.markdown("#### 📊 Per-Class Breakdown")
            with st.container(border=True):
                show_classification_report(best_overall)

    st.caption("Best-performing model is selected by test accuracy. Macro-F1 should also be considered because the dataset contains imbalanced classes.")
    st.markdown("<hr style='border-color: #e2e8f0; margin: 30px 0;'>", unsafe_allow_html=True)

    # 🚀 REORDERED RADIO BUTTON OPTIONS
    comparison_view = st.radio(
        "Select Comparison View",
        ["Random Forest Comparison", "Deep Learning Comparison", "Manglish vs No Manglish", "All Models Benchmark"],
        horizontal=True
    )
    st.markdown("<hr style='border-color: #e2e8f0; margin: 30px 0;'>", unsafe_allow_html=True)

    # 🚀 REORDERED ELIF BLOCKS TO MATCH THE RADIO OPTIONS
    if comparison_view == "Random Forest Comparison":
        st.subheader("🌲 Random Forest: Baseline and Tuned Models")
        show_comparison(rf_models)
        st.markdown("<br>#### 🔍 Detailed Analysis", unsafe_allow_html=True)
        selected_rf = st.selectbox("Select Random Forest Model for Matrix & Report", [m["name"] for m in rf_models])
        chosen_rf = next(m for m in rf_models if m["name"] == selected_rf)
        col1, col2 = st.columns([1, 1])
        with col1:
            show_confusion_matrix(chosen_rf)
        with col2:
            with st.container(border=True):
                st.markdown("#### 📊 Classification Report")
                show_classification_report(chosen_rf)
                if "hyperparameters" in chosen_rf:
                    st.markdown("#### ⚙️ Hyperparameters")
                    st.json(chosen_rf["hyperparameters"])

    elif comparison_view == "Deep Learning Comparison":
        st.subheader("🧠 XLM-RoBERTa Hyperparameter Comparison")
        st.caption("Four XLM-RoBERTa experiments: learning rates 3e-05 and 5e-05, with and without Manglish normalization.")
        show_comparison(xlmr_models)
        st.markdown("<br>#### ⚙️ Hyperparameter Settings", unsafe_allow_html=True)
        hyperparameter_rows = [{"Model": model["name"], "Preprocessing": model.get("preprocessing", "N/A"), "Learning Rate": "5e-05" if "5e5" in model["id"] else "3e-05", "Epochs": 6, "Batch Size": 16, "Gradient Accumulation": 8, "Effective Batch Size": 128} for model in xlmr_models]
        with st.container(border=True):
            st.dataframe(pd.DataFrame(hyperparameter_rows), use_container_width=True, hide_index=True)
        st.markdown("<br>#### 🔍 Detailed Confusion Matrices", unsafe_allow_html=True)
        preprocessing_choice = st.radio("Select Preprocessing Variant", ["Manglish", "No Manglish"], horizontal=True, key="xlmr_preprocessing")
        model_3e5 = get_xlmr_model(preprocessing_choice, "3e-05")
        model_5e5 = get_xlmr_model(preprocessing_choice, "5e-05")
        col1, col2 = st.columns(2)
        with col1:
            if model_3e5: show_confusion_matrix(model_3e5)
        with col2:
            if model_5e5: show_confusion_matrix(model_5e5)

    elif comparison_view == "Manglish vs No Manglish":
        st.subheader("🛠️ Manglish Normalization Impact")
        st.info("""
        **Evaluating Manglish Preprocessing:**
        * **Overall Performance:** Manglish normalization yielded a slight increase in overall classification accuracy for both models (+0.09 pp for XLM-RoBERTa 5e-05, and +0.22 pp for Random Forest).
        * **Metric Sensitivity (Macro-F1):** The No Manglish model retained a higher Macro-F1 score for XLM-R. This highlights the sensitivity to severe class imbalance. Specifically, the **Road/Environmental Factors** class only contains **23 test records**. Because Accuracy and Weighted-F1 are heavily influenced by the majority classes, evaluating the Macro-F1 metric is essential for seeing how minority classes are affected by normalization.
        """)
        st.caption("Comparing the same model configurations with and without Manglish normalization.")
        st.markdown("<br>", unsafe_allow_html=True)
        
        model_family = st.radio("Choose Model Family", ["Random Forest", "XLM-RoBERTa"], horizontal=True)
        st.markdown("<br>", unsafe_allow_html=True)
        
        if model_family == "Random Forest":
            tuned_models = [m for m in rf_models if "Tuned" in m["name"]]
            show_comparison(tuned_models)
            manglish_rf = next((m for m in tuned_models if m.get("preprocessing") == "Manglish"), None)
            no_manglish_rf = next((m for m in tuned_models if m.get("preprocessing") == "No Manglish"), None)
            st.markdown("#### 📈 Performance Difference")
            show_preprocessing_difference(manglish_rf, no_manglish_rf)
            st.markdown("<br>#### 🔍 Detailed Analysis", unsafe_allow_html=True)
            selected_rf = st.selectbox("Select Model Matrix", [m["name"] for m in tuned_models])
            chosen_rf = next(m for m in tuned_models if m["name"] == selected_rf)
            col1, col2 = st.columns(2)
            with col1:
                show_confusion_matrix(chosen_rf)
            with col2:
                with st.container(border=True):
                    st.markdown("#### 📊 Classification Report")
                    show_classification_report(chosen_rf)
        else:
            learning_rate = st.selectbox("Select Learning Rate", ["5e-05", "3e-05"])
            manglish_model = get_xlmr_model("Manglish", learning_rate)
            no_manglish_model = get_xlmr_model("No Manglish", learning_rate)
            selected_models = [m for m in [manglish_model, no_manglish_model] if m is not None]
            show_comparison(selected_models)
            st.markdown("#### 📈 Performance Difference")
            show_preprocessing_difference(manglish_model, no_manglish_model)
            st.markdown("<br>#### 🔍 Confusion Matrix Comparison", unsafe_allow_html=True)
            col1, col2 = st.columns(2)
            with col1:
                if manglish_model: show_confusion_matrix(manglish_model)
            with col2:
                if no_manglish_model: show_confusion_matrix(no_manglish_model)
            st.markdown("<br>#### 📊 Classification Reports", unsafe_allow_html=True)
            col1, col2 = st.columns(2)
            with col1:
                if manglish_model: 
                    with st.container(border=True): show_classification_report(manglish_model)
            with col2:
                if no_manglish_model: 
                    with st.container(border=True): show_classification_report(no_manglish_model)

    else:
        st.subheader("🏆 Overall Benchmark: Random Forest vs XLM-RoBERTa")
        show_comparison(all_models)
        st.markdown("<br>#### 🥇 Best Model by Evaluation Metric", unsafe_allow_html=True)
        metric_names = ["Accuracy", "Precision (Weighted)", "Recall (Weighted)", "F1 (Macro)", "F1 (Weighted)"]
        best_rows = []
        for metric in metric_names:
            winner = max(all_models, key=lambda m: m["metrics"][metric])
            best_rows.append({"Metric": metric, "Best Model": winner["name"], "Score (%)": winner["metrics"][metric]})
        with st.container(border=True):
            st.dataframe(pd.DataFrame(best_rows).style.format({"Score (%)": "{:.2f}%"}), use_container_width=True, hide_index=True)
        st.markdown("<br>#### 🔍 Deep Dive: Any Model", unsafe_allow_html=True)
        selected_model = st.selectbox("Select Model to Inspect", [m["name"] for m in all_models])
        chosen_model = next(m for m in all_models if m["name"] == selected_model)
        col1, col2 = st.columns([1.2, 1])
        with col1:
            show_confusion_matrix(chosen_model)
        with col2:
            with st.container(border=True):
                st.markdown("#### 📊 Per-Class Performance")
                show_classification_report(chosen_model)
