import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import plotly.express as px
import numpy as np
import json
import html
from pathlib import Path

st.set_page_config(page_title="Road Accident Cause Dashboard", page_icon="🚧", layout="wide", initial_sidebar_state="collapsed")
DATA_DIR = Path(__file__).resolve().parent / "data"

# ============================================================
# DESIGN TOKENS
# ============================================================
INK, SLATE, MUTED = "#0f172a", "#334155", "#64748b"
AMBER, CYAN, VIOLET, ROSE = "#ff9f1c", "#06b6d4", "#8b5cf6", "#fb7185"
CAUSE_COLORS = {"Human Factors": AMBER, "Road/Environmental Factors": CYAN, "Vehicle Factors": VIOLET, "Unknown": "#94a3b8"}
METRIC_COLORS = [INK, CYAN, VIOLET, AMBER, ROSE]
FONT_URL = "https://fonts.googleapis.com/css2?family=Sora:wght@500;600;700;800&family=DM+Sans:wght@400;500;600;700&display=swap"

st.markdown(f"""
<style>
@import url('{FONT_URL}');
html, body, [class*="css"], [class*="st-"] {{ font-family: 'DM Sans', sans-serif !important; }}
h1, h2, h3, h4, h5 {{ font-family: 'Sora', sans-serif !important; color: {INK} !important; font-weight: 700 !important; letter-spacing: -0.025em; }}
.stApp {{
    background:
        radial-gradient(900px 500px at 8% -5%, rgba(255,159,28,.18), transparent 60%),
        radial-gradient(800px 520px at 95% 0%, rgba(6,182,212,.18), transparent 60%),
        radial-gradient(700px 600px at 60% 100%, rgba(139,92,246,.12), transparent 60%),
        #f5f7fb;
    background-attachment: fixed;
}}
.block-container {{ padding-top: 2rem; max-width: 1280px; }}
header[data-testid="stHeader"] {{ background: transparent; }}

/* ---------- HERO ---------- */
.hero {{
    position: relative; overflow: hidden; border-radius: 28px; padding: 54px 48px 64px; margin-bottom: 28px;
    background: radial-gradient(600px 300px at 85% 0%, rgba(6,182,212,.35), transparent 65%),
                radial-gradient(500px 300px at 0% 100%, rgba(255,159,28,.28), transparent 65%), #0b1220;
    box-shadow: 0 30px 60px -20px rgba(11,18,32,.55);
}}
.hero h1 {{ color: #fff !important; font-size: clamp(2rem, 4.2vw, 3.4rem); line-height: 1.05; margin: 0 0 14px; max-width: 760px; }}
.hero p {{ color: #cbd5e1; font-size: 1.05rem; max-width: 640px; margin: 0 0 24px; line-height: 1.6; }}
.hero .pill {{
    display: inline-block; padding: 7px 14px; margin: 0 8px 8px 0; border-radius: 999px; font-size: .85rem; font-weight: 600;
    color: #e2e8f0; background: rgba(255,255,255,.08); border: 1px solid rgba(255,255,255,.16); backdrop-filter: blur(8px);
}}
.hero .pill b {{ color: {AMBER}; }}
.lane {{ position: absolute; left: 0; right: 0; bottom: 22px; height: 4px;
    background: repeating-linear-gradient(90deg, {AMBER} 0 38px, transparent 38px 76px); opacity: .9;
    animation: drive 2.4s linear infinite; }}
@keyframes drive {{ to {{ background-position: -76px 0; }} }}
@media (prefers-reduced-motion: reduce) {{ .lane {{ animation: none; }} }}

/* ---------- GLASS CARDS ---------- */
[data-testid="stVerticalBlockBorderWrapper"] {{
    background: rgba(255,255,255,.72); backdrop-filter: blur(14px);
    border: 1px solid rgba(255,255,255,.9); border-radius: 22px; padding: 10px;
    box-shadow: 0 1px 0 rgba(255,255,255,.8) inset, 0 18px 40px -18px rgba(15,23,42,.18);
}}
[data-testid="stMetric"] {{
    background: rgba(255,255,255,.8); backdrop-filter: blur(12px); border: 1px solid #fff; border-radius: 20px;
    padding: 20px 20px 16px; box-shadow: 0 14px 30px -16px rgba(15,23,42,.22); border-left: 5px solid {AMBER};
}}
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] > div, [data-testid="stMetricLabel"] p {{
    font-weight: 600 !important; color: {MUTED} !important; font-size: .92rem !important;
    white-space: normal !important; overflow: visible !important; text-overflow: clip !important;
}}
[data-testid="stMetricValue"] {{ font-family: 'Sora', sans-serif !important; font-weight: 800 !important; color: {INK} !important; font-size: 1.9rem !important; }}
[data-testid="stMetricValue"] > div {{ overflow: visible !important; text-overflow: clip !important; }}

/* ---------- FILTER FORM ---------- */
[data-testid="stForm"] {{
    background: rgba(255,255,255,.75); backdrop-filter: blur(14px); border: 1px solid #fff; border-radius: 22px;
    padding: 24px 28px; margin-bottom: 28px; box-shadow: 0 18px 40px -20px rgba(15,23,42,.22);
}}
[data-testid="stFormSubmitButton"] button {{
    background: {INK} !important; color: #fff !important; border: 0 !important; border-radius: 999px !important;
    font-weight: 700 !important; padding: 6px 28px !important; transition: all .2s;
}}
[data-testid="stFormSubmitButton"] button:hover {{ background: {AMBER} !important; color: {INK} !important; box-shadow: 0 10px 24px -8px rgba(255,159,28,.7) !important; }}
span[data-baseweb="tag"] {{ background: {INK} !important; border-radius: 999px !important; }}
span[data-baseweb="tag"] span {{ color: #fff !important; }}

/* ---------- TABS (pill style) ---------- */
.stTabs [data-baseweb="tab-list"] {{
    gap: 6px; padding: 6px; margin-bottom: 26px; width: fit-content; border-radius: 999px;
    background: rgba(255,255,255,.7); backdrop-filter: blur(12px); border: 1px solid #fff; box-shadow: 0 10px 24px -14px rgba(15,23,42,.25);
}}
.stTabs [data-baseweb="tab"] {{ border-radius: 999px; padding: 10px 22px; font-weight: 700; color: {MUTED}; background: transparent; height: auto; }}
.stTabs [aria-selected="true"] {{ background: {INK}; color: #fff !important; }}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {{ display: none; }}

/* ---------- SEGMENTED RADIO ---------- */
div[role="radiogroup"] {{ gap: 8px; }}
div[role="radiogroup"] > label {{ background: rgba(255,255,255,.8); border: 1px solid #e2e8f0; border-radius: 999px; padding: 6px 16px; transition: all .15s; }}
div[role="radiogroup"] > label:has(input:checked) {{ background: {INK}; border-color: {INK}; }}
div[role="radiogroup"] > label:has(input:checked) p {{ color: #fff !important; }}
div[role="radiogroup"] > label > div:first-child {{ display: none; }}

[data-testid="stDataFrame"] {{ border-radius: 14px; overflow: hidden; }}
hr {{ border-color: rgba(15,23,42,.08) !important; }}

/* ---------- SECTION HEADINGS ---------- */
.sec {{ display: flex; align-items: center; gap: 12px; margin: 8px 0 14px; }}
.sec i {{ width: 6px; height: 28px; border-radius: 4px; background: linear-gradient({AMBER}, {CYAN}); }}
.sec h3 {{ margin: 0 !important; font-size: 1.35rem !important; }}

/* ---------- MANGLISH TABLE ---------- */
.manglish-table {{ width: 100%; border-collapse: separate; border-spacing: 0 8px; font-size: 15px; }}
.manglish-table th {{ text-align: left; padding: 10px 20px; font-family: 'Sora', sans-serif; font-weight: 700; font-size: .9rem; color: {MUTED}; }}
.manglish-table td {{ padding: 16px 20px; background: #fff; width: 50%; box-shadow: 0 8px 20px -14px rgba(15,23,42,.3); }}
.manglish-table td:first-child {{ border-radius: 14px 0 0 14px; color: #9f1239; border-left: 5px solid {ROSE}; }}
.manglish-table td:last-child {{ border-radius: 0 14px 14px 0; color: #065f46; font-weight: 600; border-right: 5px solid #10b981; }}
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
    with open(DATA_DIR / "model_results.json", "r", encoding="utf-8") as f:
        return json.load(f)

@st.cache_data
def load_feature_data():
    files = {"tfidf": "top_tfidf_terms_per_class.csv", "keywords": "top_keywords_per_class.csv",
             "platform_counts": "class_counts_by_platform.csv", "class_counts": "class_counts.csv"}
    return {k: (pd.read_csv(DATA_DIR / v) if (DATA_DIR / v).exists() else pd.DataFrame()) for k, v in files.items()}

@st.cache_data
def load_normalization_data():
    p = DATA_DIR / "normalization_comparison.xlsx"
    return pd.read_excel(p) if p.exists() else None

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
# HELPERS
# ============================================================
def section(title):
    st.markdown(f"<div class='sec'><i></i><h3>{title}</h3></div>", unsafe_allow_html=True)

def style_fig(fig, height=None):
    fig.update_layout(template="plotly_white", plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="DM Sans, sans-serif", color=SLATE, size=13),
                      hoverlabel=dict(bgcolor=INK, font=dict(color="white", family="DM Sans"), bordercolor=INK))
    if height: fig.update_layout(height=height)
    fig.update_xaxes(showline=False, zeroline=False)
    fig.update_yaxes(showline=False, zeroline=False, gridcolor="rgba(15,23,42,.07)")
    return fig

def show_comparison(models):
    if not models:
        st.warning("No model results available.")
        return

    def sort_key(m):
        name, prep = m.get("name", ""), m.get("preprocessing", "")
        if not prep:
            prep = "No Manglish" if "No Manglish" in name else ("Manglish" if "Manglish" in name else "Z_Other")
        base = name.replace("No Manglish", "").replace("Manglish", "").replace("—", "").replace("-", "").strip(" ()")
        return (m.get("family", ""), base, prep)

    ms = sorted(models, key=sort_key)
    disp = ["Accuracy", "Precision", "Recall", "Macro-F1", "Weighted-F1"]
    keys = ["Accuracy", "Precision (Weighted)", "Recall (Weighted)", "F1 (Macro)", "F1 (Weighted)"]
    table = pd.DataFrame({(m.get("family", "Model"), m["name"]): [m["metrics"].get(k, 0) for k in keys] for m in ms}, index=disp)
    table.index.name = "Evaluation Metric"

    section("Performance metrics")
    st.dataframe(table.style.format("{:.2f}%").background_gradient(cmap="YlGnBu", axis=1), use_container_width=True)

    flat = pd.DataFrame([{"Model": m["name"], **{d: m["metrics"].get(k, 0) for d, k in zip(disp, keys)}} for m in ms])
    melted = flat.melt(id_vars=["Model"], value_vars=disp, var_name="Metric", value_name="Score")
    section("Performance comparison")
    fig = px.bar(melted, x="Model", y="Score", color="Metric", barmode="group", text="Score",
                 color_discrete_sequence=METRIC_COLORS, category_orders={"Model": [m["name"] for m in ms], "Metric": disp})
    fig.update_traces(texttemplate="%{text:.1f}", textposition="outside", marker_cornerradius=8, marker_line_width=0,
                      hovertemplate="<b>%{x}</b><br>%{fullData.name}: %{y:.2f}%<extra></extra>")
    style_fig(fig, 540).update_layout(xaxis_title="", yaxis_title="Score (%)", bargap=.25, bargroupgap=.06,
                                      legend=dict(orientation="h", y=1.14, title=None), margin=dict(t=90, b=90, l=30, r=20))
    fig.update_yaxes(range=[0, 108])
    with st.container(border=True):
        st.plotly_chart(fig, use_container_width=True)

def show_confusion_matrix(model):
    cm = np.asarray(model["confusion_matrix"], dtype=int)
    n = len(labels)
    if cm.shape != (n, n):
        st.error("Confusion matrix dimensions do not match the configured labels.")
        return
    rt, ct = cm.sum(axis=1), cm.sum(axis=0)
    correct, total = int(np.trace(cm)), int(cm.sum())
    prec = np.divide(np.diag(cm), ct, out=np.zeros(n), where=ct != 0)
    rec = np.divide(np.diag(cm), rt, out=np.zeros(n), where=rt != 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(n), where=(prec + rec) != 0)
    acc = 100 * correct / total if total else 0.0
    macro = 100 * float(f1.mean())
    wtd = 100 * float(np.average(f1, weights=rt)) if total else 0.0

    short = {"Human Factors": "Human", "Road/Environmental Factors": "Road / Env.", "Unknown": "Unknown", "Vehicle Factors": "Vehicle"}
    names = [html.escape(short.get(str(l), str(l))) for l in labels]
    heads = "".join(f'<th class="h">{x}</th>' for x in names)
    rows = []
    for i, nm in enumerate(names):
        cells = ""
        for j in range(n):
            share = cm[i, j] / rt[i] if rt[i] else 0
            if i == j:
                bg, fg = f"rgba(6,182,212,{0.15 + 0.8 * share:.2f})", ("#fff" if share > .55 else "#0e4f5c")
            else:
                bg, fg = f"rgba(251,113,133,{min(0.08 + 2.2 * share, 0.85):.2f})", "#7f1d3a"
            cells += (f'<td class="c" style="background:{bg};color:{fg}" title="Actual: {html.escape(str(labels[i]))} | Predicted: {html.escape(str(labels[j]))}">'
                      f'<b>{cm[i, j]:,}</b><small>{share * 100:.1f}%</small></td>')
        rows.append(f'<tr><th class="r">{nm}</th>{cells}<td class="s"><b>{rec[i] * 100:.1f}%</b><small>{cm[i, i]:,} / {rt[i]:,}</small></td></tr>')
    pcells = "".join(f'<td class="s"><b>{prec[j] * 100:.1f}%</b><small>{cm[j, j]:,} / {ct[j]:,}</small></td>' for j in range(n))
    stats = [("Accuracy", f"{acc:.1f}%"), ("Macro-F1", f"{macro:.1f}%"), ("Weighted-F1", f"{wtd:.1f}%"),
             ("Total samples", f"{total:,}"), ("Correct", f"{correct:,}"), ("Misclassified", f"{total - correct:,}")]
    cards = "".join(f'<div class="k"><small>{a}</small><b>{b}</b></div>' for a, b in stats)

    page = f"""<html><head><style>
    @import url('{FONT_URL}');
    *{{box-sizing:border-box}} body{{margin:0;font-family:'DM Sans',sans-serif;color:{INK};background:transparent}}
    .wrap{{padding:6px 4px 12px;overflow-x:auto}}
    .t{{font-family:'Sora',sans-serif;font-weight:800;font-size:17px;margin:4px 0 4px}}
    .sub{{font-size:12px;color:{MUTED};margin-bottom:12px}}
    table{{width:100%;border-collapse:separate;border-spacing:5px;table-layout:fixed;min-width:500px}}
    th,td{{text-align:center;overflow-wrap:anywhere}}
    .h{{font-size:11px;font-weight:700;color:{MUTED};padding:6px 2px}}
    .r{{font-size:11px;font-weight:700;color:{MUTED};text-align:left;width:84px;padding:4px}}
    .c{{height:74px;border-radius:14px;transition:transform .15s}} .c:hover{{transform:scale(1.05)}}
    .c b{{font-family:'Sora',sans-serif;font-size:20px;display:block}} .c small{{font-size:10px;opacity:.85}}
    .s{{background:#fff;border-radius:12px;padding:8px 3px;box-shadow:0 4px 12px -6px rgba(15,23,42,.25)}}
    .s b{{font-size:13px;color:#0f766e;display:block}} .s small{{font-size:10px;color:{MUTED};display:block;margin-top:4px}}
    .lg{{font-size:11px;color:{MUTED};margin-top:10px}} .d{{display:inline-block;width:10px;height:10px;border-radius:3px;margin:0 4px 0 0}}
    .g{{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-top:14px}}
    .k{{background:{INK};border-radius:14px;padding:11px 6px;text-align:center}}
    .k small{{display:block;font-size:10px;color:#94a3b8}} .k b{{display:block;font-family:'Sora',sans-serif;font-size:17px;margin-top:4px;color:#fff}}
    </style></head><body><div class="wrap">
    <div class="t">{html.escape(str(model['name']))}</div>
    <div class="sub">Rows: actual class · Columns: predicted class · Darker cell = larger share of that actual class</div>
    <table><thead><tr><th class="r">Actual ↓ / Predicted →</th>{heads}<th class="h">Recall</th></tr></thead>
    <tbody>{''.join(rows)}<tr><th class="r">Precision</th>{pcells}<td></td></tr></tbody></table>
    <div class="lg"><span class="d" style="background:rgba(6,182,212,.8)"></span>Correct (diagonal)&nbsp;&nbsp;
    <span class="d" style="background:rgba(251,113,133,.6)"></span>Misclassified</div>
    <div class="g">{cards}</div></div></body></html>"""
    with st.container(border=True):
        components.html(page, height=690, scrolling=True)
        st.caption("Recall reads across each row; precision reads down each column. Macro-F1 treats all classes equally, Weighted-F1 accounts for class support.")

def show_classification_report(model):
    rep = model["report"]
    rdf = pd.DataFrame([{"Cause Category": l, "Precision": rep[l]["precision"], "Recall": rep[l]["recall"], "F1-Score": rep[l]["f1"], "Support": rep[l]["support"]} for l in labels])
    st.dataframe(rdf.style.format({"Precision": "{:.3f}", "Recall": "{:.3f}", "F1-Score": "{:.3f}"})
                 .background_gradient(subset=["Precision", "Recall", "F1-Score"], cmap="YlGnBu"), use_container_width=True, hide_index=True)

def get_xlmr_model(preprocessing, learning_rate):
    tok = "5e5" if learning_rate == "5e-05" else "3e5"
    return next((m for m in xlmr_models if m.get("preprocessing") == preprocessing and tok in m["id"]), None)

def show_preprocessing_difference(mg, nm):
    if not mg or not nm:
        st.warning("Missing model results for comparison.")
        return
    for col, (key, title) in zip(st.columns(3), [("Accuracy", "Accuracy"), ("F1 (Weighted)", "Weighted-F1"), ("F1 (Macro)", "Macro-F1")]):
        a, b = mg["metrics"][key], nm["metrics"][key]
        col.metric(title, f"{a:.2f}%", f"{a - b:+.2f} pp")
    st.caption("Values show Manglish performance and the difference relative to No Manglish. Positive values favour Manglish.")

def show_feature_table(data, title, cmap="YlGnBu"):
    section(title)
    if data.empty:
        st.info("Feature data is not available.")
        return
    num = data.select_dtypes(include="number").columns.tolist()
    styled = data.style.background_gradient(subset=num, cmap=cmap) if num else data.style
    with st.container(border=True):
        st.dataframe(styled, use_container_width=True, hide_index=True, height=380)

# ============================================================
# HERO + FILTERS
# ============================================================
st.markdown(f"""
<div class="hero">
  <h1>What really causes road accidents in Malaysia?</h1>
  <p>Posts from X, Reddit and Facebook, written in English, Malay and Manglish, sorted into causes by machine learning.</p>
  <span class="pill"><b>{len(df):,}</b> posts analysed</span>
  <span class="pill"><b>{df['platform'].nunique()}</b> platforms</span>
  <span class="pill"><b>{len(all_models)}</b> models compared</span>
  <span class="pill">Best accuracy <b>{best_overall['metrics']['Accuracy']:.1f}%</b></span>
  <div class="lane"></div>
</div>
""", unsafe_allow_html=True)

with st.form("dashboard_filters"):
    section("Filter the data")
    c1, c2 = st.columns(2)
    with c1:
        plat_opts = sorted(df["platform"].dropna().unique().tolist())
        sel_plat = st.multiselect("Platform", options=plat_opts, default=plat_opts)
    with c2:
        cat_opts = sorted(df["cause_category"].dropna().unique().tolist())
        sel_cat = st.multiselect("Cause category", options=cat_opts, default=cat_opts)
    st.form_submit_button("Apply filters")

filtered_df = df[df["platform"].isin(sel_plat) & df["cause_category"].isin(sel_cat)].copy()
tab_home, tab_features, tab_models = st.tabs(["Overview", "Textual features & data", "Model performance"])

# ============================================================
# TAB 1: OVERVIEW
# ============================================================
with tab_home:
    c1, c2, c3 = st.columns(3)
    c1.metric("Total posts analysed", f"{len(filtered_df):,}")
    c2.metric("Platforms covered", filtered_df["platform"].nunique())
    c3.metric("Top cause", filtered_df["cause_category"].mode().iloc[0] if not filtered_df.empty else "N/A")
    st.markdown("<br>", unsafe_allow_html=True)

    left, right = st.columns([1.5, 1])
    with left:
        section("Cause category distribution")
        if not filtered_df.empty:
            counts = filtered_df["cause_category"].value_counts().reset_index()
            counts.columns = ["Cause Category", "Count"]
            fig = px.bar(counts, x="Count", y="Cause Category", color="Cause Category", text="Count", orientation="h",
                         color_discrete_map=CAUSE_COLORS)
            style_fig(fig, 400).update_layout(showlegend=False, yaxis={"categoryorder": "total ascending", "title": ""}, margin=dict(l=0, r=20, t=10, b=0))
            fig.update_traces(marker_cornerradius=10, marker_line_width=0, textposition="outside", texttemplate="%{text:,}",
                              hovertemplate="<b>%{y}</b><br>Count: %{x:,}<extra></extra>")
            with st.container(border=True):
                st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No posts match the selected filters.")
    with right:
        section("Platform share")
        if not filtered_df.empty:
            pc = filtered_df["platform"].value_counts().reset_index()
            pc.columns = ["Platform", "Count"]
            fig = px.pie(pc, names="Platform", values="Count", hole=0.62, color_discrete_sequence=[INK, CYAN, AMBER, VIOLET, ROSE])
            style_fig(fig, 400).update_layout(margin=dict(t=10, b=10, l=0, r=0), legend=dict(orientation="h", y=-0.05))
            fig.update_traces(textinfo="percent", marker=dict(line=dict(color="white", width=3)), hovertemplate="<b>%{label}</b><br>Count: %{value:,}<extra></extra>")
            with st.container(border=True):
                st.plotly_chart(fig, use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)
    section("Confirmed accident feed")
    st.caption("A scrolling selection of real posts. Hover over the cards to pause.")
    confirmed = filtered_df[filtered_df["cause_category"] != "Unknown"]
    k = min(15, len(confirmed))
    if k > 0:
        sample = confirmed.sample(n=k, random_state=42)
        emojis = {"X": "🐦", "Twitter": "🐦", "Reddit": "🤖", "Facebook": "📘"}
        cards = ""
        for _, r in sample.iterrows():
            plat, cause = str(r.get("platform", "Unknown")), str(r.get("cause_category", "Unknown"))
            title, content = str(r.get("post_title", "")), str(r.get("text_content", ""))
            color = CAUSE_COLORS.get(cause, CYAN)
            cards += f"""<div class="post-card" style="--c:{color}">
              <div class="post-header"><b>{emojis.get(plat, '💬')} {html.escape(plat)}</b><span class="badge" style="--c:{color}">{html.escape(cause)}</span></div>
              <div class="post-title">{html.escape(title[:90])}</div>
              <div class="post-content">{html.escape(content[:250])}{'...' if len(content) > 250 else ''}</div></div>"""
        components.html(f"""<html><head><style>
        @import url('{FONT_URL}');
        body{{margin:0;font-family:'DM Sans',sans-serif;background:transparent}}
        .wrap{{width:100%;overflow:hidden;padding:16px 0 24px;-webkit-mask-image:linear-gradient(to right,transparent,#000 4%,#000 96%,transparent);mask-image:linear-gradient(to right,transparent,#000 4%,#000 96%,transparent)}}
        .track{{display:flex;gap:22px;width:max-content;animation:scroll 50s linear infinite;padding-left:22px}}
        .track:hover{{animation-play-state:paused}}
        .post-card{{width:380px;flex-shrink:0;background:rgba(255,255,255,.9);border:1px solid #fff;border-top:5px solid var(--c);border-radius:20px;padding:22px;
          box-shadow:0 18px 36px -18px rgba(15,23,42,.3);transition:transform .2s}}
        .post-card:hover{{transform:translateY(-5px)}}
        .post-header{{display:flex;justify-content:space-between;align-items:center;margin-bottom:14px;color:{INK}}}
        .badge{{background:color-mix(in srgb,var(--c) 18%,white);color:{INK};padding:5px 12px;border-radius:999px;font-size:12px;font-weight:700}}
        .post-title{{font-family:'Sora',sans-serif;font-weight:700;color:{INK};margin-bottom:10px;font-size:15px;line-height:1.4}}
        .post-content{{color:{SLATE};line-height:1.6;font-size:14px;display:-webkit-box;-webkit-line-clamp:4;-webkit-box-orient:vertical;overflow:hidden}}
        @keyframes scroll{{to{{transform:translateX(calc(-50% - 11px))}}}}
        @media (prefers-reduced-motion:reduce){{.track{{animation:none}}}}
        </style></head><body><div class="wrap"><div class="track">{cards}{cards}</div></div></body></html>""", height=340, scrolling=False)
    else:
        st.info("No confirmed accident posts available.")

# ============================================================
# TAB 2: TEXTUAL FEATURES
# ============================================================
with tab_features:
    section("Preprocessing impact (Objective 2)")
    c1, c2 = st.columns(2)
    c1.metric("Records changed by normalization", "68.25%", "11,022 of 16,150 records", delta_color="normal")
    c2.metric("Records unchanged", "31.75%", "5,128 of 16,150 records", delta_color="off")
    st.caption("Share of posts that needed Manglish handling and standardization before model training.")
    st.markdown("<br>", unsafe_allow_html=True)

    section("Manglish normalization examples")
    st.caption("Informal text mixing English and Malay, turned into standard terms for machine learning.")
    if df_norm is not None and not df_norm.empty:
        ch = df_norm[df_norm["normalization_changed"] == True].copy()
        ch["cleaned_text"] = ch["cleaned_text"].astype(str).str.strip()
        display_df = ch.drop_duplicates(subset=["cleaned_text"])[["cleaned_text", "normalized_text"]].rename(
            columns={"cleaned_text": "Before Normalization (Manglish)", "normalized_text": "After Normalization (Standardized)"})
        top_examples = display_df.head(10).to_dict(orient="records")
    else:
        top_examples = [
            {"Before Normalization (Manglish)": "accident sbb break tak function", "After Normalization (Standardized)": "kemalangan sebab brek tidak berfungsi"},
            {"Before Normalization (Manglish)": "tayar burst kat highway lepastu jam teruk", "After Normalization (Standardized)": "tayar pecah di lebuh raya lepas itu sesak teruk"},
            {"Before Normalization (Manglish)": "dia drive mmg laju gila mcm nak fly", "After Normalization (Standardized)": "dia pandu memang laju sangat macam hendak terbang"},
            {"Before Normalization (Manglish)": "traffic light merah dia still jalan", "After Normalization (Standardized)": "lampu isyarat merah dia masih jalan"},
            {"Before Normalization (Manglish)": "lorry tu overload then block the whole road", "After Normalization (Standardized)": "lori itu muatan berlebihan kemudian sekat seluruh jalan"},
            {"Before Normalization (Manglish)": "takdan nk elak motor tu laju sgt", "After Normalization (Standardized)": "tidak sempat hendak elak motosikal itu laju sangat"},
        ]
        display_df = pd.DataFrame(top_examples)

    tbl = "<table class='manglish-table'><thead><tr><th>Before (mixed Manglish)</th><th>After (standardized)</th></tr></thead><tbody>"
    for row in top_examples:
        tbl += f"<tr><td>{html.escape(str(row['Before Normalization (Manglish)']))}</td><td>{html.escape(str(row['After Normalization (Standardized)']))}</td></tr>"
    st.markdown(tbl + "</tbody></table>", unsafe_allow_html=True)
    if df_norm is not None and not df_norm.empty and len(display_df) > 10:
        with st.expander("View full normalization log"):
            st.dataframe(display_df.iloc[10:], use_container_width=True, hide_index=True)

    st.markdown("<br>", unsafe_allow_html=True)
    section("Dataset distribution overview")
    c1, c2 = st.columns(2)
    with c1: show_feature_table(feature_data["platform_counts"], "Class counts by platform")
    with c2: show_feature_table(feature_data["class_counts"], "Overall class counts")
    st.markdown("<br>", unsafe_allow_html=True)
    section("Extracted textual features (Manglish content)")
    c1, c2 = st.columns(2)
    with c1: show_feature_table(feature_data["keywords"], "Top keywords per class", "GnBu")
    with c2: show_feature_table(feature_data["tfidf"], "Top TF-IDF terms per class", "GnBu")

# ============================================================
# TAB 3: MODEL PERFORMANCE
# ============================================================
with tab_models:
    section("Best performing model overall")
    with st.container(border=True):
        c1, c2 = st.columns([1, 2])
        with c1:
            st.markdown(f"<h3 style='margin-top:0'>{html.escape(best_overall['name'])}</h3>", unsafe_allow_html=True)
            st.caption(f"{best_overall['family']} · Preprocessing: {best_overall.get('preprocessing', 'N/A')}")
            a, b = st.columns(2)
            a.metric("Accuracy", f"{best_overall['metrics']['Accuracy']:.2f}%")
            b.metric("Weighted-F1", f"{best_overall['metrics']['F1 (Weighted)']:.2f}%")
            a, b = st.columns(2)
            a.metric("Macro-F1", f"{best_overall['metrics']['F1 (Macro)']:.2f}%")
            b.metric("Recall", f"{best_overall['metrics']['Recall (Weighted)']:.2f}%")
        with c2:
            st.markdown("#### Per-class breakdown")
            show_classification_report(best_overall)
    st.caption("Best model is chosen by test accuracy. Also check Macro-F1, because the classes are imbalanced.")
    st.markdown("<br>", unsafe_allow_html=True)

    view = st.radio("Comparison view", ["Random Forest Comparison", "Deep Learning Comparison", "Manglish vs No Manglish", "All Models Benchmark"], horizontal=True)
    st.markdown("<br>", unsafe_allow_html=True)

    if view == "Random Forest Comparison":
        section("Random Forest: baseline and tuned models")
        show_comparison(rf_models)
        section("Detailed analysis")
        name = st.selectbox("Select Random Forest model", [m["name"] for m in rf_models])
        m = next(x for x in rf_models if x["name"] == name)
        c1, c2 = st.columns(2)
        with c1: show_confusion_matrix(m)
        with c2:
            with st.container(border=True):
                st.markdown("#### Classification report")
                show_classification_report(m)
                if "hyperparameters" in m:
                    st.markdown("#### Hyperparameters")
                    st.json(m["hyperparameters"])

    elif view == "Deep Learning Comparison":
        section("XLM-RoBERTa hyperparameter comparison")
        st.caption("Four experiments: learning rates 3e-05 and 5e-05, with and without Manglish normalization.")
        show_comparison(xlmr_models)
        section("Hyperparameter settings")
        hp = [{"Model": m["name"], "Preprocessing": m.get("preprocessing", "N/A"), "Learning Rate": "5e-05" if "5e5" in m["id"] else "3e-05",
               "Epochs": 6, "Batch Size": 16, "Gradient Accumulation": 8, "Effective Batch Size": 128} for m in xlmr_models]
        with st.container(border=True):
            st.dataframe(pd.DataFrame(hp), use_container_width=True, hide_index=True)
        section("Detailed confusion matrices")
        prep = st.radio("Preprocessing variant", ["Manglish", "No Manglish"], horizontal=True, key="xlmr_preprocessing")
        c1, c2 = st.columns(2)
        m3, m5 = get_xlmr_model(prep, "3e-05"), get_xlmr_model(prep, "5e-05")
        with c1:
            if m3: show_confusion_matrix(m3)
        with c2:
            if m5: show_confusion_matrix(m5)

    elif view == "Manglish vs No Manglish":
        section("Manglish normalization impact")
        st.caption("Same model settings, with and without Manglish normalization.")
        fam = st.radio("Model family", ["Random Forest", "XLM-RoBERTa"], horizontal=True)
        if fam == "Random Forest":
            tuned = [m for m in rf_models if "Tuned" in m["name"]]
            show_comparison(tuned)
            section("Performance difference")
            show_preprocessing_difference(next((m for m in tuned if m.get("preprocessing") == "Manglish"), None),
                                          next((m for m in tuned if m.get("preprocessing") == "No Manglish"), None))
            section("Detailed analysis")
            name = st.selectbox("Select model", [m["name"] for m in tuned])
            m = next(x for x in tuned if x["name"] == name)
            c1, c2 = st.columns(2)
            with c1: show_confusion_matrix(m)
            with c2:
                with st.container(border=True):
                    st.markdown("#### Classification report")
                    show_classification_report(m)
        else:
            lr = st.selectbox("Learning rate", ["5e-05", "3e-05"])
            mg, nm = get_xlmr_model("Manglish", lr), get_xlmr_model("No Manglish", lr)
            show_comparison([m for m in [mg, nm] if m])
            section("Performance difference")
            show_preprocessing_difference(mg, nm)
            section("Confusion matrix comparison")
            c1, c2 = st.columns(2)
            with c1:
                if mg: show_confusion_matrix(mg)
            with c2:
                if nm: show_confusion_matrix(nm)
            section("Classification reports")
            c1, c2 = st.columns(2)
            with c1:
                if mg:
                    with st.container(border=True): show_classification_report(mg)
            with c2:
                if nm:
                    with st.container(border=True): show_classification_report(nm)

    else:
        section("Overall benchmark: Random Forest vs XLM-RoBERTa")
        show_comparison(all_models)
        section("Best model by evaluation metric")
        rows = []
        for metric in ["Accuracy", "Precision (Weighted)", "Recall (Weighted)", "F1 (Macro)", "F1 (Weighted)"]:
            w = max(all_models, key=lambda m: m["metrics"][metric])
            rows.append({"Metric": metric, "Best Model": w["name"], "Score (%)": w["metrics"][metric]})
        with st.container(border=True):
            st.dataframe(pd.DataFrame(rows).style.format({"Score (%)": "{:.2f}%"}), use_container_width=True, hide_index=True)
        section("Deep dive: any model")
        name = st.selectbox("Select model to inspect", [m["name"] for m in all_models])
        m = next(x for x in all_models if x["name"] == name)
        c1, c2 = st.columns([1.2, 1])
        with c1: show_confusion_matrix(m)
        with c2:
            with st.container(border=True):
                st.markdown("#### Per-class performance")
                show_classification_report(m)
