import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import plotly.express as px
import numpy as np
import json
import html
import re
from difflib import SequenceMatcher
from pathlib import Path

FYP_TITLE = "Text Preprocessing for Road Accidents Classification Using Social Media"
st.set_page_config(page_title=FYP_TITLE, page_icon="🚧", layout="wide", initial_sidebar_state="collapsed")
DATA_DIR = Path(__file__).resolve().parent / "data"

# ============================================================
# DESIGN TOKENS
# ============================================================
INK, SLATE, MUTED = "#0f172a", "#334155", "#64748b"
AMBER, CYAN, VIOLET, ROSE = "#ff9f1c", "#06b6d4", "#8b5cf6", "#fb7185"
CAUSE_COLORS = {"Human Factors": AMBER, "Road/Environmental Factors": CYAN, "Vehicle Factors": VIOLET, "Unclassified": "#94a3b8"}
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
.hero h1 {{ color: #fff !important; font-size: clamp(2rem, 4.2vw, 3.4rem); line-height: 1.05; margin: 0 0 14px; max-width: 920px; }}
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
    background: rgba(255,255,255,.78); backdrop-filter: blur(14px);
    border: 1px solid rgba(255,255,255,.95); border-radius: 22px; padding: 14px 16px;
    box-shadow: 0 1px 0 rgba(255,255,255,.8) inset, 0 18px 40px -18px rgba(15,23,42,.18);
}}
[data-testid="stMetric"] {{
    background: rgba(255,255,255,.86); backdrop-filter: blur(12px); border: 1px solid #fff; border-radius: 20px;
    padding: 18px 20px 15px; box-shadow: 0 14px 30px -16px rgba(15,23,42,.22); border-left: 5px solid {AMBER};
}}
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] > div, [data-testid="stMetricLabel"] p {{
    font-weight: 600 !important; color: {MUTED} !important; font-size: .9rem !important;
    white-space: normal !important; overflow: visible !important; text-overflow: clip !important;
}}
[data-testid="stMetricValue"] {{ font-family: 'Sora', sans-serif !important; font-weight: 800 !important; color: {INK} !important; font-size: 1.85rem !important; }}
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

/* ---------- SEGMENTED RADIO (scoped to stRadio only) ---------- */
[data-testid="stRadio"] div[role="radiogroup"] {{ gap: 8px; flex-wrap: wrap; }}
[data-testid="stRadio"] div[role="radiogroup"] > label {{ background: rgba(255,255,255,.82); border: 1px solid #e2e8f0; border-radius: 999px; padding: 6px 15px; transition: all .15s; }}
[data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) {{ background: {INK}; border-color: {INK}; }}
[data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) p {{ color: #fff !important; }}
[data-testid="stRadio"] div[role="radiogroup"] > label > div:first-child {{ display: none; }}

/* ---------- EXPANDER (prevent radio-CSS bleed & icon/text overlap) ---------- */
[data-testid="stExpander"] {{
    background: rgba(255,255,255,.82);
    border: 1px solid #e2e8f0;
    border-radius: 16px;
    overflow: hidden;
}}
[data-testid="stExpander"] summary {{
    display: flex !important;
    align-items: center !important;
    gap: 10px !important;
    padding: 12px 16px !important;
    white-space: normal !important;
    overflow: visible !important;
}}
[data-testid="stExpander"] summary > div,
[data-testid="stExpander"] summary span,
[data-testid="stExpander"] summary p {{
    position: static !important;
    margin: 0 !important;
    text-indent: 0 !important;
    overflow: visible !important;
    white-space: normal !important;
}}
[data-testid="stExpander"] summary svg {{
    flex-shrink: 0 !important;
    position: static !important;
}}

[data-testid="stDataFrame"] {{ border-radius: 14px; overflow: hidden; }}
hr {{ border-color: rgba(15,23,42,.08) !important; }}

/* ---------- SECTION HEADINGS ---------- */
.sec {{ display: flex; align-items: center; gap: 12px; margin: 16px 0 14px; }}
.sec i {{ width: 6px; height: 26px; border-radius: 4px; background: linear-gradient({AMBER}, {CYAN}); }}
.sec h3 {{ margin: 0 !important; font-size: 1.3rem !important; }}

/* Hide only the workflow radio; keep it mounted for diagram click handling. */
[data-testid="stElementContainer"]:has(#workflow-radio-anchor),
[data-testid="stElementContainer"]:has(#workflow-radio-anchor) + [data-testid="stElementContainer"]:has([data-testid="stRadio"]) {{ display: none !important; }}

/* ---------- STAGE INSPECTOR CARD ---------- */
.stage-panel-head {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    flex-wrap: wrap;
    margin-bottom: 12px;
    padding-bottom: 12px;
    border-bottom: 1px solid rgba(15,23,42,.07);
    animation: rise .45s cubic-bezier(.2,.8,.2,1) backwards;
}}
.stage-panel-title {{
    font-family: 'Sora', sans-serif;
    font-size: 1.15rem;
    font-weight: 700;
    color: {INK};
    margin: 0;
}}
.stage-chip {{
    display: inline-block;
    padding: 5px 13px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 700;
    background: linear-gradient(90deg, rgba(6,182,212,.16), rgba(139,92,246,.14));
    color: #0e7490;
    border: 1px solid rgba(6,182,212,.25);
}}
.stage-desc {{
    color: {SLATE};
    font-size: 0.96rem;
    line-height: 1.65;
    margin: 0 0 14px;
    animation: rise .5s .06s cubic-bezier(.2,.8,.2,1) backwards;
}}
.token-tags {{
    display: flex;
    flex-wrap: wrap;
    gap: 7px;
    margin-top: 8px;
}}
.token-tag {{
    background: #f8fafc;
    color: {INK};
    border: 1px solid #e2e8f0;
    border-radius: 999px;
    padding: 5px 12px;
    font-size: 12.5px;
    font-weight: 600;
    transition: transform .15s ease, border-color .15s ease, background .15s ease;
}}
.token-tag:hover {{
    transform: translateY(-2px);
    border-color: {CYAN};
    background: #ffffff;
}}

/* ---------- STEP-BY-STEP TRANSFORMATION FLOW ---------- */
.tx-flow {{
    display: flex;
    flex-direction: column;
    gap: 0;
    margin-bottom: 18px;
}}
.tx-step {{
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-left: 5px solid var(--accent, {CYAN});
    border-radius: 16px;
    padding: 15px 18px;
    box-shadow: 0 10px 24px -18px rgba(15,23,42,.24);
    transition: transform .22s ease, box-shadow .22s ease, border-color .22s ease, opacity .22s ease;
    animation: rise .55s cubic-bezier(.2,.8,.2,1) backwards;
}}
.tx-step:nth-of-type(1) {{ animation-delay: .04s; }}
.tx-step:nth-of-type(3) {{ animation-delay: .12s; }}
.tx-step:nth-of-type(5) {{ animation-delay: .20s; }}
.tx-step:nth-of-type(7) {{ animation-delay: .28s; }}
.tx-step:hover {{
    transform: translateY(-2px);
    box-shadow: 0 16px 30px -18px rgba(15,23,42,.32);
    border-color: #cbd5e1;
}}
.tx-step-head {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    flex-wrap: wrap;
    margin-bottom: 9px;
}}
.tx-step-left {{
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
}}
.tx-num {{
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 26px;
    height: 26px;
    border-radius: 999px;
    background: var(--accent, {INK});
    color: #ffffff;
    font-family: 'Sora', sans-serif;
    font-size: 12px;
    font-weight: 800;
    flex-shrink: 0;
}}
.tx-title {{
    font-family: 'Sora', sans-serif;
    font-size: 0.96rem;
    font-weight: 700;
    color: {INK};
}}
.tx-tag {{
    font-size: 11.5px;
    font-weight: 700;
    color: {MUTED};
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 999px;
    padding: 3px 10px;
}}
.tx-body {{
    background: #f8fafc;
    border: 1px solid #eef2f6;
    border-radius: 12px;
    padding: 12px 14px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
    font-size: 13.5px;
    line-height: 1.62;
    color: {INK};
    white-space: pre-wrap;
    word-break: break-word;
}}
.tx-connector {{
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 8px;
    padding: 7px 0;
    color: {MUTED};
    font-size: 12px;
    font-weight: 700;
    animation: fadeIn .5s ease backwards;
}}
.tx-connector span {{
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 22px;
    height: 22px;
    border-radius: 999px;
    background: #ffffff;
    border: 1px solid #e2e8f0;
    color: {INK};
    box-shadow: 0 4px 10px -6px rgba(15,23,42,.25);
}}

/* ---------- MANGLISH TABLE ---------- */
.manglish-table {{ width: 100%; border-collapse: separate; border-spacing: 0 8px; font-size: 15px; }}
.manglish-table th {{ text-align: left; padding: 10px 20px; font-family: 'Sora', sans-serif; font-weight: 700; font-size: .9rem; color: {MUTED}; }}
.manglish-table td {{ padding: 14px 18px; background: #fff; width: 50%; box-shadow: 0 8px 20px -14px rgba(15,23,42,.3); }}
.manglish-table td:first-child {{ border-radius: 14px 0 0 14px; color: #9f1239; border-left: 5px solid {ROSE}; }}
.manglish-table td:last-child {{ border-radius: 0 14px 14px 0; color: #065f46; font-weight: 600; border-right: 5px solid #10b981; }}

/* ---------- PRETTY TABLES ---------- */
.pt-wrap {{ overflow: auto; border-radius: 18px; background: #fff; border: 1px solid #eef1f6; box-shadow: 0 14px 30px -18px rgba(15,23,42,.3); margin-bottom: 0; }}
.pt {{ width: 100%; border-collapse: separate; border-spacing: 0; font-size: 14px; }}
.pt thead th {{ position: sticky; top: 0; z-index: 1; background: {INK}; color: #fff; font-family: 'Sora', sans-serif; font-weight: 600; font-size: .82rem; text-align: left; padding: 14px 16px; white-space: nowrap; }}
.pt td {{ padding: 12px 16px; border-bottom: 1px solid #f1f5f9; color: {SLATE}; vertical-align: middle; }}
.pt tbody tr:nth-child(even) td {{ background: #f8fafc; }}
.pt tbody tr:hover td {{ background: #fff4dc; }}
.pt tbody tr:last-child td {{ border-bottom: 0; }}
.pt td:first-child {{ font-weight: 700; color: {INK}; }}
.pt .bar {{ position: relative; min-width: 120px; height: 30px; border-radius: 9px; background: #eef2f7; overflow: hidden; }}
.pt .bar i {{ position: absolute; inset: 0 auto 0 0; border-radius: 9px; background: linear-gradient(90deg, rgba(6,182,212,.55), rgba(139,92,246,.5)); }}
.pt .bar.top i {{ background: linear-gradient(90deg, rgba(255,159,28,.85), rgba(255,159,28,.5)); }}
.pt .bar b {{ position: relative; display: block; line-height: 30px; text-align: right; padding-right: 10px; font-size: 13px; color: {INK}; font-variant-numeric: tabular-nums; }}
.pt .dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 8px; }}

/* ---------- MOTION ---------- */
@keyframes rise {{ from {{ opacity: 0; transform: translateY(16px); }} to {{ opacity: 1; transform: none; }} }}
@keyframes fadeIn {{ from {{ opacity: 0; }} to {{ opacity: 1; }} }}
@keyframes grow {{ from {{ transform: scaleX(0); }} to {{ transform: scaleX(1); }} }}
@keyframes growY {{ from {{ transform: scaleY(0); }} to {{ transform: scaleY(1); }} }}
@keyframes floatA {{ 0%, 100% {{ transform: translate(0,0) scale(1); }} 50% {{ transform: translate(-40px,30px) scale(1.15); }} }}
@keyframes floatB {{ 0%, 100% {{ transform: translate(0,0) scale(1); }} 50% {{ transform: translate(50px,-26px) scale(1.2); }} }}

.hero {{ animation: rise .8s cubic-bezier(.2,.8,.2,1) backwards; }}
.hero::before, .hero::after {{ content: ""; position: absolute; border-radius: 50%; pointer-events: none; filter: blur(8px); }}
.hero::before {{ width: 340px; height: 340px; right: -90px; top: -120px; background: radial-gradient(circle, rgba(6,182,212,.5), transparent 65%); animation: floatA 10s ease-in-out infinite; }}
.hero::after {{ width: 300px; height: 300px; left: -80px; bottom: -140px; background: radial-gradient(circle, rgba(255,159,28,.45), transparent 65%); animation: floatB 12s ease-in-out infinite; }}
.hero h1, .hero p, .hero .pill {{ position: relative; z-index: 1; }}
.hero h1 {{ animation: rise .8s .15s cubic-bezier(.2,.8,.2,1) backwards; }}
.hero p {{ animation: rise .8s .3s cubic-bezier(.2,.8,.2,1) backwards; }}
.hero .pill {{ animation: rise .7s backwards; transition: transform .25s, background .25s; }}
.hero .pill:hover {{ transform: translateY(-3px); background: rgba(255,255,255,.16); }}
.hero .pill:nth-of-type(1) {{ animation-delay: .45s; }} .hero .pill:nth-of-type(2) {{ animation-delay: .55s; }}
.hero .pill:nth-of-type(3) {{ animation-delay: .65s; }} .hero .pill:nth-of-type(4) {{ animation-delay: .75s; }}

[data-testid="stMetric"] {{ animation: rise .6s cubic-bezier(.2,.8,.2,1) backwards; transition: transform .25s ease, box-shadow .25s ease, border-color .25s ease; }}
[data-testid="stMetric"]:hover {{ transform: translateY(-4px); box-shadow: 0 22px 36px -16px rgba(15,23,42,.3); border-left-color: {CYAN}; }}
[data-testid="stVerticalBlockBorderWrapper"] {{ animation: rise .65s cubic-bezier(.2,.8,.2,1) backwards; transition: transform .25s ease, box-shadow .25s ease; }}
[data-testid="stVerticalBlockBorderWrapper"]:hover {{ transform: translateY(-3px); box-shadow: 0 1px 0 rgba(255,255,255,.8) inset, 0 26px 46px -18px rgba(15,23,42,.28); }}
.stTabs [data-baseweb="tab-panel"] {{ animation: fadeIn .5s ease backwards; }}
.stTabs [data-baseweb="tab"] {{ transition: background .25s ease, color .25s ease, transform .2s ease; }}
.stTabs [data-baseweb="tab"]:hover {{ color: {INK}; transform: translateY(-1px); }}
[data-testid="stRadio"] div[role="radiogroup"] > label:hover {{ transform: translateY(-2px); box-shadow: 0 8px 18px -10px rgba(15,23,42,.35); }}
[data-testid="stRadio"] div[role="radiogroup"] > label {{ transition: all .2s ease; }}
[data-testid="stFormSubmitButton"] button:hover {{ transform: translateY(-2px); }}
[data-testid="stFormSubmitButton"] button:active {{ transform: scale(.96); }}
.js-plotly-plot {{ animation: fadeIn .9s ease backwards; }}

.sec i {{ transform-origin: top; animation: growY .6s cubic-bezier(.2,.8,.2,1) backwards; }}
.pt tbody tr, .manglish-table tbody tr {{ animation: rise .5s cubic-bezier(.2,.8,.2,1) backwards; }}
.pt td, .manglish-table td {{ transition: background .2s ease; }}
.pt .bar i {{ transform-origin: left; animation: grow 1.1s cubic-bezier(.2,.8,.2,1) .25s backwards; }}
.pt tbody tr:nth-child(1), .manglish-table tbody tr:nth-child(1) {{ animation-delay: 0.10s; }}
.pt tbody tr:nth-child(2), .manglish-table tbody tr:nth-child(2) {{ animation-delay: 0.15s; }}
.pt tbody tr:nth-child(3), .manglish-table tbody tr:nth-child(3) {{ animation-delay: 0.20s; }}
.pt tbody tr:nth-child(4), .manglish-table tbody tr:nth-child(4) {{ animation-delay: 0.25s; }}
.pt tbody tr:nth-child(5), .manglish-table tbody tr:nth-child(5) {{ animation-delay: 0.30s; }}
.pt tbody tr:nth-child(6), .manglish-table tbody tr:nth-child(6) {{ animation-delay: 0.35s; }}
.pt tbody tr:nth-child(7), .manglish-table tbody tr:nth-child(7) {{ animation-delay: 0.40s; }}
.pt tbody tr:nth-child(8), .manglish-table tbody tr:nth-child(8) {{ animation-delay: 0.45s; }}
.pt tbody tr:nth-child(9), .manglish-table tbody tr:nth-child(9) {{ animation-delay: 0.50s; }}
.pt tbody tr:nth-child(10), .manglish-table tbody tr:nth-child(10) {{ animation-delay: 0.55s; }}
.pt tbody tr:nth-child(11), .manglish-table tbody tr:nth-child(11) {{ animation-delay: 0.60s; }}
.pt tbody tr:nth-child(12), .manglish-table tbody tr:nth-child(12) {{ animation-delay: 0.65s; }}

@media (prefers-reduced-motion: reduce) {{ *, *::before, *::after {{ animation: none !important; transition: none !important; }} }}
</style>
""", unsafe_allow_html=True)

# ============================================================
# DATA LOADING & CLEANING
# ============================================================
def clean_model_name(name):
    cleaned = re.sub(r"\s*[\(\[]?\s*(?:no[_\s-]*manglish|with[_\s-]*manglish|manglish)\s*[\)\]]?\s*", " ", str(name), flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*[—–\-|:]+\s*$", "", cleaned)
    cleaned = re.sub(r"^\s*[—–\-|:]+\s*", "", cleaned)
    cleaned = re.sub(r"\s*[—–\-|:]+\s*[—–\-|:]+\s*", " — ", cleaned)
    return re.sub(r"\s{2,}", " ", cleaned).strip()

def normalize_label(val):
    s = str(val).strip()
    if s.lower() == "unknown":
        return "Unclassified"
    return s

def clean_table_columns(df_in):
    if df_in is None or df_in.empty:
        return pd.DataFrame()
    out = df_in.copy()
    rename_map = {
        "cause_category": "Accident Cause",
        "Cause Category": "Accident Cause",
        "cause": "Accident Cause",
        "platform": "Platform",
        "count": "Post Count",
        "term": "Term",
        "keyword": "Keyword",
        "score": "Score",
        "tfidf_score": "TF-IDF Score",
        "cleaned_text": "Original Text",
        "normalized_text": "Standardized Text",
    }
    out = out.rename(columns={k: v for k, v in rename_map.items() if k in out.columns})
    out.columns = [normalize_label(c) for c in out.columns]
    for col in out.select_dtypes(include=["object", "string"]).columns:
        out[col] = out[col].map(normalize_label)
    return out

@st.cache_data
def load_predictions():
    d = pd.read_pickle(DATA_DIR / "final_predictions.pkl")
    if "cause_category" in d.columns:
        d["accident_cause"] = d["cause_category"].map(normalize_label)
    elif "Cause Category" in d.columns:
        d["accident_cause"] = d["Cause Category"].map(normalize_label)
    else:
        d["accident_cause"] = "Unclassified"
    if "platform" in d.columns:
        d["platform"] = d["platform"].map(normalize_label)
    return d

@st.cache_data
def load_model_data():
    with open(DATA_DIR / "model_results.json", "r", encoding="utf-8") as f:
        data = json.load(f)
    data["labels"] = [normalize_label(l) for l in data.get("labels", [])]
    for m in data.get("models", []) + data.get("validation", []):
        m["name"] = clean_model_name(m.get("name", ""))
        if "report" in m and isinstance(m["report"], dict):
            m["report"] = {normalize_label(k): v for k, v in m["report"].items()}
    return data

@st.cache_data
def load_feature_data():
    files = {
        "keywords": "top_keywords_per_class.csv",
        "platform_counts": "class_counts_by_platform.csv",
        "class_counts": "class_counts.csv",
    }
    return {k: (clean_table_columns(pd.read_csv(DATA_DIR / v)) if (DATA_DIR / v).exists() else pd.DataFrame()) for k, v in files.items()}

@st.cache_data
def load_normalization_data():
    p = DATA_DIR / "normalization_comparison.xlsx"
    return pd.read_excel(p) if p.exists() else None

@st.cache_data
def load_preprocessing_examples(path):
    return pd.read_excel(path)

try:
    df = load_predictions()
    model_data = load_model_data()
except Exception as e:
    st.error(f"Unable to load dashboard data: {e}")
    st.stop()

feature_data = load_feature_data()
df_norm = load_normalization_data()
prep_path = DATA_DIR / "tokenized_stopped_dataset.xlsx"
prep = None
if prep_path.exists():
    try:
        prep = load_preprocessing_examples(prep_path)
    except Exception as exc:
        st.warning(f"Unable to load preprocessing workbook: {exc}")

labels = model_data["labels"]
all_models = [m for m in model_data.get("models", []) if m.get("split") == "test"]
validation_models = model_data.get("validation", [])
if not validation_models:
    st.error("Please install the updated data/model_results.json alongside app.py.")
    st.stop()
if not all_models:
    st.error("No saved model results are available.")
    st.stop()

seen_names = set()
for i, m in enumerate(all_models):
    base = clean_model_name(m["name"])
    if base in seen_names:
        m["name"] = f"{base} [{i + 1}]"
    else:
        m["name"] = base
    seen_names.add(m["name"])

norm_ready = df_norm is not None and not df_norm.empty and {"cleaned_text", "normalized_text"}.issubset(df_norm.columns)
if norm_ready:
    valid_norm = df_norm.dropna(subset=["cleaned_text", "normalized_text"]).copy()
    changed_mask = valid_norm["cleaned_text"].astype(str).ne(valid_norm["normalized_text"].astype(str))
    norm_total = len(valid_norm)
    norm_changed = int(changed_mask.sum())
else:
    norm_total, norm_changed = 16150, 11022
norm_unchanged = norm_total - norm_changed
norm_rate = 100 * norm_changed / norm_total if norm_total else 0
unchanged_rate = 100 * norm_unchanged / norm_total if norm_total else 0
rf_models = [m for m in all_models if m["family"] == "Random Forest"]
xlmr_models = [m for m in all_models if m["family"] == "XLM-RoBERTa"]

# ============================================================
# HELPERS
# ============================================================
def transformation_diff(before, after):
    """Return exact output with changed tokens bold, plus removed source tokens."""
    pattern = r"\w+|[^\w\s]+|\s+"
    a, b = re.findall(pattern, before), re.findall(pattern, after)
    aa = [x for x in a if not x.isspace()]
    bb = [x for x in b if not x.isspace()]
    changed, removed = set(), []
    for tag, i, j, k, l in SequenceMatcher(None, aa, bb, autojunk=False).get_opcodes():
        if tag != "equal":
            changed.update(range(k, l))
        if tag in ("delete", "replace"):
            removed.extend(aa[i:j])
    parts, pos = [], 0
    for token in b:
        escaped = html.escape(token)
        if not token.isspace():
            if pos in changed:
                escaped = f"<strong>{escaped}</strong>"
            pos += 1
        parts.append(escaped)
    return "".join(parts), removed


def select_transformation_records(pool, limit=10):
    """Select relevant, diverse real records for demonstration, not evaluation."""
    def canonical(value):
        return " ".join(re.findall(r"[a-z0-9]+", str(value).lower()))

    accident = re.compile(r"\b(?:accidents?|crash(?:es|ed)?|collision|kemalangan|eksiden|nahas|(?:di|me|ter)?langgar|(?:di|me|ter)?rempuh|terbabas|terbalik|bertembung)\b", re.I)
    cause = re.compile(r"\b(?:brek|brakes?|licin|lubang|potholes?|mengantuk|ngantuk|mabuk|cuai|laju|speeding|reckless|hujan|tayar|tyres?|tires?|pancit|rosak|telefon|phone|simpang|selekoh|jarak|mengelak|memandu|pemandu|rider|motor|motosikal|kereta|car|lorry|lori)\b", re.I)
    candidates = []
    for idx, row in pool.iterrows():
        body = canonical(row.get("text_content", "")) if pd.notna(row.get("text_content")) else ""
        title = canonical(row.get("post_title", "")) if pd.notna(row.get("post_title")) else ""
        combined = canonical(row["combined_text"])
        body = body or combined
        normalized = canonical(row["normalized_text"])
        if not accident.search(combined + " " + normalized):
            continue
        body_hits = len(set(cause.findall(body)))
        if not (accident.search(body) or body_hits):
            continue
        raw = str(row["combined_text"])
        length = len(raw.split())
        if not 5 <= length <= 20 or len(raw) > 180:
            continue
        if not cause.search(body + " " + normalized):
            continue
        score = (4 * bool(accident.search(body)) + 2 * min(body_hits, 4)
                 + min(len(set(cause.findall(normalized))), 4)
                 + 2 * (8 <= length <= 15)
                 + 3 * int(raw != str(row["cleaned_text"]))
                 + 4 * int(row["cleaned_text"] != row["normalized_text"])
                 + 3 * int(row["normalized_text"] != row["tokenized_text"]))
        category = normalize_label(row.get("cause_category", "Unclassified"))
        platform = str(row.get("platform", ""))
        candidates.append((score, idx, body, title, combined, category, platform))
    candidates.sort(key=lambda x: -x[0])
    chosen, titles, bodies, combined_seen = [], set(), set(), set()
    groups, platforms = {}, {}
    while candidates and len(chosen) < limit:
        candidates.sort(key=lambda x: -(x[0] - 3 * groups.get(x[5], 0) - 2 * platforms.get(x[6], 0)))
        accepted = False
        for item in candidates:
            score, idx, body, title, combined, category, platform = item
            title_key = (platform, title)
            if (title and title_key in titles) or body in bodies or combined in combined_seen:
                continue
            words = set(body.split())
            if any(len(words & prev) / max(1, len(words | prev)) >= .65 for prev in [set(x[2].split()) for x in chosen]):
                continue
            chosen.append(item)
            titles.add(title_key); bodies.add(body); combined_seen.add(combined)
            groups[category] = groups.get(category, 0) + 1
            platforms[platform] = platforms.get(platform, 0) + 1
            candidates.remove(item)
            accepted = True
            break
        if not accepted:
            break
    return pool.loc[[x[1] for x in chosen]]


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

def pretty_table(data, bars=None, fmt=None, best=None, height=None, no_bar_cols=None):
    fmt, best = fmt or {}, best or []
    no_bar_set = set(no_bar_cols or [])
    data = data.reset_index(drop=True)
    num = [c for c in data.columns if pd.api.types.is_numeric_dtype(data[c]) and c not in no_bar_set]
    if bars is None:
        bars = {c: (0, float(data[c].max()) or 1.0) for c in num}
    elif bars is False:
        bars = {}
    tops = {c: data[c].idxmax() for c in best if c in num and data[c].notna().any()}

    def cell(col, i, v):
        if pd.isna(v):
            return "<td>—</td>"
        if col in no_bar_set:
            f = fmt.get(col)
            try:
                t = f.format(v) if f else (f"{int(v):,}" if float(v).is_integer() else f"{v:,.3f}")
            except Exception:
                t = str(v)
            return f'<td style="text-align:right;font-weight:700;color:{INK}">{html.escape(t)}</td>'
        if col in num:
            f = fmt.get(col)
            try:
                t = f.format(v) if f else (f"{v:,}" if float(v).is_integer() and not isinstance(v, float) else f"{v:,.3f}")
            except Exception:
                t = str(v)
            if col in bars:
                lo, hi = bars[col]
                w = max(0.0, min(100.0, 100 * (float(v) - lo) / ((hi - lo) or 1)))
                top = " top" if tops.get(col) == i else ""
                return f'<td><div class="bar{top}"><i style="width:{w:.1f}%"></i><b>{html.escape(t)}</b></div></td>'
            return f'<td style="text-align:right">{html.escape(t)}</td>'
        sv = normalize_label(v)
        if sv in CAUSE_COLORS:
            return f'<td><span class="dot" style="background:{CAUSE_COLORS[sv]}"></span>{html.escape(sv)}</td>'
        return f"<td>{html.escape(sv)}</td>"

    head = "".join(f"<th>{html.escape(normalize_label(c))}</th>" for c in data.columns)
    body = "".join("<tr>" + "".join(cell(c, i, row[c]) for c in data.columns) + "</tr>" for i, row in data.iterrows())
    h = f"max-height:{height}px;" if height else ""
    st.markdown(f'<div class="pt-wrap" style="{h}"><table class="pt"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>', unsafe_allow_html=True)

def show_merged_keywords_table(kw_df, selected_cause="All Causes", height=380):
    if kw_df is None or kw_df.empty:
        st.info("Feature data is not available.")
        return

    df_k = kw_df.copy()
    cause_col = df_k.columns[0]
    kw_col = df_k.columns[1] if len(df_k.columns) > 1 else None
    cnt_col = df_k.columns[2] if len(df_k.columns) > 2 else None

    df_k[cause_col] = df_k[cause_col].map(normalize_label)
    if selected_cause != "All Causes":
        df_k = df_k[df_k[cause_col] == selected_cause]

    if df_k.empty:
        st.info("No keywords match the selected cause.")
        return

    max_cnt = 1.0
    if cnt_col and pd.api.types.is_numeric_dtype(df_k[cnt_col]) and df_k[cnt_col].notna().any():
        max_cnt = float(df_k[cnt_col].max()) or 1.0

    grouped = list(df_k.groupby(cause_col, sort=False))
    rows_html = []

    for cause_name, grp in grouped:
        dot_color = CAUSE_COLORS.get(str(cause_name), CYAN)
        span = len(grp)
        for idx, (_, r) in enumerate(grp.iterrows()):
            tr_parts = []
            if idx == 0:
                tr_parts.append(
                    f'<td rowspan="{span}" style="vertical-align:top;padding-top:16px;font-weight:700;color:{INK};border-right:1px solid #f1f5f9">'
                    f'<span class="dot" style="background:{dot_color}"></span>{html.escape(str(cause_name))}</td>'
                )
            if kw_col:
                tr_parts.append(
                    f'<td style="font-weight:400;color:{SLATE}">{html.escape(normalize_label(r[kw_col]))}</td>'
                )
            if cnt_col:
                v = r[cnt_col]
                if pd.notna(v) and pd.api.types.is_numeric_dtype(df_k[cnt_col]):
                    w = max(0.0, min(100.0, 100.0 * float(v) / max_cnt))
                    lbl = f"{int(v):,}" if float(v).is_integer() else f"{float(v):,.2f}"
                    tr_parts.append(
                        f'<td><div class="bar"><i style="width:{w:.1f}%"></i><b>{html.escape(lbl)}</b></div></td>'
                    )
                else:
                    tr_parts.append(f"<td>{html.escape(normalize_label(v))}</td>")
            rows_html.append("<tr>" + "".join(tr_parts) + "</tr>")

    headers = ["Accident Cause"] + ([kw_col] if kw_col else []) + ([cnt_col] if cnt_col else [])
    head_html = "".join(f"<th>{html.escape(str(h))}</th>" for h in headers)
    h_style = f"max-height:{height}px;" if height else ""
    st.markdown(
        f'<div class="pt-wrap" style="{h_style}"><table class="pt"><thead><tr>{head_html}</tr></thead>'
        f'<tbody>{"".join(rows_html)}</tbody></table></div>',
        unsafe_allow_html=True,
    )

def show_comparison(models):
    if not models:
        st.warning("No model results available.")
        return

    ms = sorted(models, key=lambda m: (m.get("family", ""), m.get("slot", 99), m.get("name", "")))
    disp = ["Accuracy", "Precision", "Recall", "Macro F1", "Weighted F1"]
    keys = ["Accuracy", "Precision (Weighted)", "Recall (Weighted)", "F1 (Macro)", "F1 (Weighted)"]
    mt = pd.DataFrame([{"Model": m["name"], "Family": m.get("family", "Model"), **{d: m["metrics"].get(k, np.nan) for d, k in zip(disp, keys)}} for m in ms])
    st.caption("Precision and recall are weighted by the number of records in each category.")
    section("Performance Metrics")
    pretty_table(mt, bars={d: (0, 100) for d in disp}, fmt={d: "{:.2f}%" for d in disp}, best=disp)

    flat = pd.DataFrame([{"Model": m["name"], **{d: m["metrics"].get(k, np.nan) for d, k in zip(disp, keys)}} for m in ms])
    melted = flat.melt(id_vars=["Model"], value_vars=disp, var_name="Metric", value_name="Score")
    section("Performance Comparison")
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
        st.error("Confusion matrix dimensions do not match the configured categories.")
        return
    rt, ct = cm.sum(axis=1), cm.sum(axis=0)
    correct, total = int(np.trace(cm)), int(cm.sum())
    prec = np.divide(np.diag(cm), ct, out=np.zeros(n), where=ct != 0)
    rec = np.divide(np.diag(cm), rt, out=np.zeros(n), where=rt != 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(n), where=(prec + rec) != 0)
    acc = 100 * correct / total if total else 0.0
    macro = 100 * float(f1.mean())
    wtd = 100 * float(np.average(f1, weights=rt)) if total else 0.0

    short = {"Human Factors": "Human", "Road/Environmental Factors": "Road / Env.", "Unclassified": "Unclassified", "Vehicle Factors": "Vehicle"}
    names = [html.escape(short.get(normalize_label(l), normalize_label(l))) for l in labels]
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
            cells += (f'<td class="c" style="background:{bg};color:{fg};animation-delay:{(i * n + j) * 0.05:.2f}s" title="Actual: {html.escape(normalize_label(labels[i]))} | Predicted: {html.escape(normalize_label(labels[j]))}">'
                      f'<b>{cm[i, j]:,}</b><small>{share * 100:.1f}%</small></td>')
        rows.append(f'<tr><th class="r">{nm}</th>{cells}<td class="s"><b>{rec[i] * 100:.1f}%</b><small>{cm[i, i]:,} / {rt[i]:,}</small></td></tr>')
    pcells = "".join(f'<td class="s"><b>{prec[j] * 100:.1f}%</b><small>{cm[j, j]:,} / {ct[j]:,}</small></td>' for j in range(n))
    stats = [("Accuracy", f"{acc:.1f}%"), ("Macro F1", f"{macro:.1f}%"), ("Weighted F1", f"{wtd:.1f}%"),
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
    .c{{height:74px;border-radius:14px;transition:transform .15s;animation:pop .55s cubic-bezier(.2,.9,.3,1.2) backwards}}
    @keyframes pop{{from{{opacity:0;transform:scale(.6)}}to{{opacity:1;transform:none}}}}
    @keyframes fade{{from{{opacity:0;transform:translateY(8px)}}to{{opacity:1;transform:none}}}}
    .k{{animation:fade .6s .6s backwards}} .s{{animation:fade .6s .3s backwards}} .t,.sub{{animation:fade .5s backwards}}
    @media (prefers-reduced-motion: reduce){{*{{animation:none!important}}}} .c:hover{{transform:scale(1.05)}}
    .c b{{font-family:'Sora',sans-serif;font-size:20px;display:block}} .c small{{font-size:10px;opacity:.85}}
    .s{{background:#fff;border-radius:12px;padding:8px 3px;box-shadow:0 4px 12px -6px rgba(15,23,42,.25)}}
    .s b{{font-size:13px;color:#0f766e;display:block}} .s small{{font-size:10px;color:{MUTED};display:block;margin-top:4px}}
    .lg{{font-size:11px;color:{MUTED};margin-top:10px}} .d{{display:inline-block;width:10px;height:10px;border-radius:3px;margin:0 4px 0 0}}
    .g{{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-top:14px}}
    .k{{background:{INK};border-radius:14px;padding:11px 6px;text-align:center}}
    .k small{{display:block;font-size:10px;color:#94a3b8}} .k b{{display:block;font-family:'Sora',sans-serif;font-size:17px;margin-top:4px;color:#fff}}
    </style></head><body><div class="wrap">
    <div class="t">{html.escape(str(model['name']))}</div>
    <div class="sub">Rows: actual category · Columns: predicted category · Darker cell = larger share of that actual category</div>
    <table><thead><tr><th class="r">Actual ↓ / Predicted →</th>{heads}<th class="h">Recall</th></tr></thead>
    <tbody>{''.join(rows)}<tr><th class="r">Precision</th>{pcells}<td></td></tr></tbody></table>
    <div class="lg"><span class="d" style="background:rgba(6,182,212,.8)"></span>Correct (diagonal)&nbsp;&nbsp;
    <span class="d" style="background:rgba(251,113,133,.6)"></span>Misclassified</div>
    <div class="g">{cards}</div></div></body></html>"""
    with st.container(border=True):
        components.html(page, height=690, scrolling=True)


def show_classification_report(model):
    rep = model["report"]
    rdf = pd.DataFrame([
        {
            "Accident Cause": normalize_label(l),
            "Precision": rep[l]["precision"] * 100,
            "Recall": rep[l]["recall"] * 100,
            "F1-Score": rep[l]["f1"] * 100,
            "Sample Count": rep[l]["support"],
        }
        for l in labels if l in rep
    ])
    pretty_table(
        rdf,
        bars={"Precision": (0, 100), "Recall": (0, 100), "F1-Score": (0, 100)},
        fmt={"Precision": "{:.2f}%", "Recall": "{:.2f}%", "F1-Score": "{:.2f}%", "Sample Count": "{:,}"},
    )

# ============================================================
# HERO + FILTERS
# ============================================================
st.markdown(f"""
<div class="hero">
  <h1>{FYP_TITLE}</h1>

  <span class="pill"><b>{len(df):,}</b> posts analysed</span>
  <span class="pill"><b>{df['platform'].nunique()}</b> platforms</span>
  <span class="pill"><b>{len(labels)}</b> categories</span>
  <div class="lane"></div>
</div>
""", unsafe_allow_html=True)

with st.form("dashboard_filters"):
    section("Dataset Overview Filters")
    c1, c2 = st.columns(2)
    with c1:
        plat_opts = sorted(df["platform"].dropna().unique().tolist())
        sel_plat = st.multiselect("Platform", options=plat_opts, default=plat_opts)
    with c2:
        cat_opts = sorted(df["accident_cause"].dropna().unique().tolist())
        sel_cat = st.multiselect("Accident Cause", options=cat_opts, default=cat_opts)
    st.form_submit_button("Apply filters")

filtered_df = df[df["platform"].isin(sel_plat) & df["accident_cause"].isin(sel_cat)].copy()
tab_home, tab_features, tab_models = st.tabs(["Dataset Overview", "Text Preprocessing and Textual Features", "Classification Model Evaluation"])

# ============================================================
# TAB 1: OVERVIEW
# ============================================================
with tab_home:
    st.caption("Filters apply only to Dataset Overview.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Selected posts", f"{len(filtered_df):,}")
    c2.metric("Selected platforms", filtered_df["platform"].nunique())
    c3.metric("Most frequent category", filtered_df["accident_cause"].mode().iloc[0] if not filtered_df.empty else "Unclassified")
    st.markdown("<br>", unsafe_allow_html=True)

    left, right = st.columns([1.5, 1])
    with left:
        section("Distribution by Road Accident Cause Category")
        if not filtered_df.empty:
            counts = filtered_df["accident_cause"].value_counts().reset_index()
            counts.columns = ["Accident Cause", "Post Count"]
            max_posts = float(counts["Post Count"].max()) if not counts.empty else 1.0
            fig = px.bar(counts, x="Post Count", y="Accident Cause", color="Accident Cause", text="Post Count", orientation="h",
                         color_discrete_map=CAUSE_COLORS)
            style_fig(fig, 400).update_layout(
                showlegend=False,
                yaxis={"categoryorder": "total ascending", "title": ""},
                margin=dict(l=0, r=55, t=28, b=0),
            )
            fig.update_xaxes(range=[0, max_posts * 1.15])
            fig.update_traces(marker_cornerradius=10, marker_line_width=0, textposition="outside", texttemplate="%{text:,}", cliponaxis=False,
                              hovertemplate="<b>%{y}</b><br>Posts: %{x:,}<extra></extra>")
            with st.container(border=True):
                st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No posts match the selected filters.")
    with right:
        section("Distribution by Platform")
        if not filtered_df.empty:
            pc = filtered_df["platform"].value_counts().reset_index()
            pc.columns = ["Platform", "Post Count"]
            fig = px.pie(pc, names="Platform", values="Post Count", hole=0.62, color_discrete_sequence=[INK, CYAN, AMBER, VIOLET, ROSE])
            style_fig(fig, 400).update_layout(margin=dict(t=10, b=10, l=0, r=0), legend=dict(orientation="h", y=-0.05))
            fig.update_traces(textinfo="percent", marker=dict(line=dict(color="white", width=3)), hovertemplate="<b>%{label}</b><br>Posts: %{value:,}<extra></extra>")
            with st.container(border=True):
                st.plotly_chart(fig, use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)
    section("Sample Social Media Posts")
    st.caption("Hover to pause.")
    confirmed = filtered_df[filtered_df["accident_cause"] != "Unclassified"].copy()

    def trim_words(text, max_chars):
        text = " ".join(str(text).split())
        if len(text) <= max_chars:
            return text
        cut = text[:max_chars].rsplit(" ", 1)[0].strip()
        return (cut if cut else text[:max_chars].strip()) + "..."

    if not confirmed.empty and "text_content" in confirmed.columns:
        content_series = confirmed["text_content"].fillna("").astype(str).str.strip()
        strict_accident_pattern = (
            r"\b(?:kemalangan|eksiden|accident|accidents|langgar|dilanggar|melanggar|"
            r"rempuh|dirempuh|merempuh|terbabas|nahas|berlanggar|bertembung|brek|brake|brakes)\b"
        )
        valid_content = confirmed[
            (content_series != "")
            & (content_series.str.lower() != "nan")
            & content_series.str.contains(strict_accident_pattern, case=False, regex=True, na=False)
        ].copy()

        valid_content["_content_len"] = valid_content["text_content"].fillna("").astype(str).str.len()
        short_content = valid_content[valid_content["_content_len"] <= 200]
        pool = short_content if not short_content.empty else valid_content.nsmallest(min(len(valid_content), 30), "_content_len")
    else:
        pool = confirmed.iloc[0:0]

    k = min(15, len(pool))
    if k > 0:
        sample = pool.sample(n=k, random_state=42)
        emojis = {"X": "🐦", "Twitter": "🐦", "Reddit": "🤖", "Facebook": "📘"}
        cards = ""
        for _, r in sample.iterrows():
            plat = normalize_label(r.get("platform", "Unclassified"))
            cause = normalize_label(r.get("accident_cause", "Unclassified"))
            title = trim_words(normalize_label(r.get("post_title", "")), 95)
            content = trim_words(normalize_label(r.get("text_content", "")), 180)
            color = CAUSE_COLORS.get(cause, CYAN)
            cards += f"""<div class="post-card" style="--c:{color}">
              <div class="post-header"><b>{emojis.get(plat, '💬')} {html.escape(plat)}</b><span class="badge" style="--c:{color}">{html.escape(cause)}</span></div>
              <div class="post-title">{html.escape(title)}</div>
              <div class="post-content">{html.escape(content)}</div></div>"""
        components.html(f"""<html><head><style>
        @import url('{FONT_URL}');
        body{{margin:0;font-family:'DM Sans',sans-serif;background:transparent}}
        .wrap{{width:100%;overflow:hidden;padding:16px 0 24px;-webkit-mask-image:linear-gradient(to right,transparent,#000 4%,#000 96%,transparent);mask-image:linear-gradient(to right,transparent,#000 4%,#000 96%,transparent)}}
        .wrap{{animation:fadeIn .9s ease backwards}} @keyframes fadeIn{{from{{opacity:0}}to{{opacity:1}}}}
        .track{{display:flex;align-items:stretch;gap:22px;width:max-content;animation:scroll 50s linear infinite;padding-left:22px}}
        .track:hover{{animation-play-state:paused}}
        .post-card{{width:380px;min-height:205px;flex-shrink:0;background:rgba(255,255,255,.9);border:1px solid #fff;border-top:5px solid var(--c);border-radius:20px;padding:22px;
          box-shadow:0 18px 36px -18px rgba(15,23,42,.3);transition:transform .2s}}
        .post-card:hover{{transform:translateY(-5px)}}
        .post-header{{display:flex;justify-content:space-between;align-items:center;margin-bottom:14px;color:{INK}}}
        .badge{{background:color-mix(in srgb,var(--c) 18%,white);color:{INK};padding:5px 12px;border-radius:999px;font-size:12px;font-weight:700}}
        .post-title{{font-family:'Sora',sans-serif;font-weight:700;color:{INK};margin-bottom:10px;font-size:15px;line-height:1.4}}
        .post-content{{color:{SLATE};line-height:1.6;font-size:14px}}
        @keyframes scroll{{to{{transform:translateX(calc(-50% - 11px))}}}}
        @media (prefers-reduced-motion:reduce){{.track{{animation:none}}}}
        </style></head><body><div class="wrap"><div class="track">{cards}{cards}</div></div></body></html>""", height=295, scrolling=False)
    else:
        st.info("No concise accident-related posts match the current filters.")

# ============================================================
# TAB 2: TEXT PREPROCESSING & FEATURES
# ============================================================
with tab_features:
    section("Text Preprocessing Workflow")
    st.caption("Select a stage to explore it.")

    required = {"combined_text", "cleaned_text", "normalized_text", "tokenized_text", "token_count_before", "token_count_after", "tokens_removed"}
    stage_keys = [
        "Text Cleaning",
        "Custom Dictionary Mapping",
        "Malaya NLP",
        "Normalized Dataset",
        "Word Tokenization",
        "Stopword Removal",
        "TF-IDF Representation",
        "Subword Tokenization",
        "Input Encoding",
        "Contextual Representation",
    ]
    if "active_workflow_stage" not in st.session_state:
        st.session_state["active_workflow_stage"] = "Text Cleaning"

    diagram_html = f"""<!DOCTYPE html>
    <html>
    <head>
    <meta charset="utf-8">
    <style>
      @import url('{FONT_URL}');
      *, *::before, *::after {{ box-sizing: border-box; }}
      html, body {{
        margin: 0;
        padding: 4px;
        background: transparent;
        font-family: 'DM Sans', sans-serif;
        color: {INK};
      }}
      .prep-shell {{
        background: linear-gradient(145deg, rgba(255,255,255,.94), rgba(248,250,252,.88));
        border: 1px solid rgba(255,255,255,.95);
        border-radius: 24px;
        padding: 20px 22px;
        box-shadow: 0 18px 36px -20px rgba(15,23,42,.22);
      }}
      .prep-grid {{
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 12px;
      }}
      .node {{
        background: #ffffff;
        border: 1.5px solid #e2e8f0;
        border-top: 3px solid #cbd5e1;
        border-radius: 16px;
        padding: 13px 15px;
        text-align: left;
        cursor: pointer;
        transition: transform 0.16s ease, border-color 0.16s ease, box-shadow 0.16s ease, background 0.16s ease;
        width: 100%;
        box-shadow: 0 6px 16px -12px rgba(15,23,42,.18);
      }}
      .node:nth-child(1) {{ border-top-color: {CYAN}; }}
      .node:nth-child(2) {{ border-top-color: {AMBER}; }}
      .node:nth-child(3) {{ border-top-color: {VIOLET}; }}
      .node:hover {{
        transform: translateY(-2px);
        border-color: #94a3b8;
        box-shadow: 0 12px 22px -14px rgba(15,23,42,.25);
      }}
      .node.active {{
        border-color: {INK};
        border-top-color: {INK};
        background: linear-gradient(180deg, #ffffff 0%, #f1f5f9 100%);
        box-shadow: 0 0 0 3px rgba(15, 23, 42, 0.09), 0 12px 22px -14px rgba(15,23,42,.28);
      }}
      .node-top {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 8px;
        margin-bottom: 4px;
      }}
      .node b {{
        font-family: 'Sora', sans-serif;
        font-size: 13.5px;
        font-weight: 700;
        color: {INK};
      }}
      .step-badge {{
        font-size: 10.5px;
        font-weight: 700;
        color: {MUTED};
        background: #f1f5f9;
        padding: 2px 7px;
        border-radius: 999px;
      }}
      .node span.desc {{
        display: block;
        font-size: 12px;
        color: {MUTED};
        line-height: 1.38;
      }}
      .arrow-down {{
        text-align: center;
        color: #64748b;
        font-size: 15px;
        font-weight: 700;
        margin: 8px 0;
        line-height: 1;
      }}
      .dataset-pill-wrap {{
        display: flex;
        justify-content: center;
      }}
      .dataset-pill {{
        background: linear-gradient(135deg, #0b1220 0%, #1e293b 100%);
        color: #ffffff;
        border: 2px solid transparent;
        border-radius: 18px;
        padding: 11px 28px;
        text-align: center;
        cursor: pointer;
        box-shadow: 0 14px 26px -14px rgba(11, 18, 32, 0.55);
        transition: transform 0.16s ease, border-color 0.16s ease, box-shadow 0.16s ease;
      }}
      .dataset-pill:hover {{
        transform: translateY(-2px);
        box-shadow: 0 18px 30px -14px rgba(11, 18, 32, 0.65);
      }}
      .dataset-pill.active {{
        border-color: {AMBER};
        box-shadow: 0 0 0 3px rgba(255, 159, 28, 0.25), 0 16px 28px -14px rgba(11, 18, 32, 0.65);
      }}
      .dataset-pill b {{
        display: block;
        font-family: 'Sora', sans-serif;
        font-size: 14.5px;
        font-weight: 700;
      }}
      .dataset-pill span {{
        display: block;
        font-size: 12px;
        color: #cbd5e1;
        margin-top: 2px;
      }}
      .branch-arrows {{
        display: flex;
        justify-content: center;
        gap: 110px;
        color: #64748b;
        font-size: 15px;
        font-weight: 700;
        margin: 8px 0 10px;
      }}
      .branches {{
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 16px;
      }}
      .branch-card {{
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 20px;
        padding: 15px 16px 16px;
        box-shadow: 0 12px 24px -16px rgba(15,23,42, 0.22);
      }}
      .branch-card.rf {{
        border-top: 4px solid {AMBER};
      }}
      .branch-card.xlm {{
        border-top: 4px solid {VIOLET};
      }}
      .branch-head {{
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        gap: 8px;
        margin-bottom: 11px;
      }}
      .branch-head b {{
        font-family: 'Sora', sans-serif;
        font-size: 14.5px;
        color: {INK};
      }}
      .branch-head span {{
        font-size: 11.5px;
        font-weight: 600;
        color: {MUTED};
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        padding: 2px 9px;
        border-radius: 999px;
      }}
      .step-stack {{
        display: flex;
        flex-direction: column;
        align-items: center;
        gap: 5px;
      }}
      .step-btn {{
        width: 100%;
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 13px;
        padding: 9px 13px;
        font-family: 'DM Sans', sans-serif;
        font-size: 13px;
        font-weight: 700;
        color: {INK};
        cursor: pointer;
        text-align: center;
        transition: transform 0.14s ease, border-color 0.14s ease, background 0.14s ease, color 0.14s ease;
      }}
      .step-btn:hover {{
        transform: translateY(-1px);
        border-color: #94a3b8;
        background: #f1f5f9;
      }}
      .step-btn.active {{
        border-color: {INK};
        background: {INK};
        color: #ffffff;
        box-shadow: 0 8px 18px -10px rgba(15, 23, 42, 0.45);
      }}
      .mini-arrow {{
        color: #94a3b8;
        font-size: 12px;
        font-weight: 700;
        line-height: 1;
      }}
      @media (max-width: 768px) {{
        .prep-grid, .branches {{ grid-template-columns: 1fr; }}
      }}
    </style>
    </head>
    <body>
      <div class="prep-shell">

        <div class="prep-grid">
          <button type="button" class="node" data-stage="Text Cleaning">
            <div class="node-top"><b>Text Cleaning</b><span class="step-badge">01</span></div>
            <span class="desc">Remove textual noise</span>
          </button>
          <button type="button" class="node" data-stage="Custom Dictionary Mapping">
            <div class="node-top"><b>Custom Dictionary Mapping</b><span class="step-badge">02</span></div>
            <span class="desc">Normalize traffic terms and slang</span>
          </button>
          <button type="button" class="node" data-stage="Malaya NLP">
            <div class="node-top"><b>Malaya NLP</b><span class="step-badge">02</span></div>
            <span class="desc">Standardize Malay spelling</span>
          </button>
        </div>

        <div class="arrow-down">↓</div>

        <div class="dataset-pill-wrap">
          <button type="button" class="dataset-pill" data-stage="Normalized Dataset">
            <b>Normalized Dataset</b>
            <span>{norm_total:,} records</span>
          </button>
        </div>

        <div class="branch-arrows">
          <span>↙</span>
          <span>↘</span>
        </div>

        <div class="branches">
          <div class="branch-card rf">
            <div class="branch-head">
              <b>Random Forest</b>
              <span>Statistical</span>
            </div>
            <div class="step-stack">
              <button type="button" class="step-btn" data-stage="Word Tokenization">Word Tokenization</button>
              <div class="mini-arrow">↓</div>
              <button type="button" class="step-btn" data-stage="Stopword Removal">Stopword Removal</button>
              <div class="mini-arrow">↓</div>
              <button type="button" class="step-btn" data-stage="TF-IDF Representation">TF-IDF Representation</button>
            </div>
          </div>

          <div class="branch-card xlm">
            <div class="branch-head">
              <b>XLM-RoBERTa</b>
              <span>Contextual</span>
            </div>
            <div class="step-stack">
              <button type="button" class="step-btn" data-stage="Subword Tokenization">Subword Tokenization</button>
              <div class="mini-arrow">↓</div>
              <button type="button" class="step-btn" data-stage="Input Encoding">Input Encoding</button>
              <div class="mini-arrow">↓</div>
              <button type="button" class="step-btn" data-stage="Contextual Representation">Contextual Representation</button>
            </div>
          </div>
        </div>

      </div>

      <script>
        const selectables = Array.from(document.querySelectorAll("[data-stage]"));
        function setActive(stageName) {{
          selectables.forEach(el => {{
            el.classList.toggle("active", el.getAttribute("data-stage") === stageName);
          }});
        }}
        setActive({json.dumps(st.session_state["active_workflow_stage"])});

        selectables.forEach(btn => {{
          btn.addEventListener("click", () => {{
            const stage = btn.getAttribute("data-stage");
            setActive(stage);
            const doc = window.parent.document;
            const anchor = doc.getElementById('workflow-radio-anchor');
            const radio = anchor?.closest('[data-testid="stElementContainer"]')?.nextElementSibling;
            const labels = Array.from((radio || doc).querySelectorAll('div[role="radiogroup"] label'));
            const match = labels.find(lbl => lbl.innerText.trim() === stage);
            if (match) {{
              match.click();
              const inp = match.querySelector('input[type="radio"]');
              if (inp) {{
                inp.checked = true;
                inp.dispatchEvent(new Event("change", {{ bubbles: true }}));
              }}
            }}
          }});
        }});
      </script>
    </body>
    </html>
    """
    components.html(diagram_html, height=520, scrolling=True)

    st.markdown("<span id='workflow-radio-anchor'></span>", unsafe_allow_html=True)
    selected_stage = st.radio(
        "Selected stage",
        options=stage_keys,
        key="active_workflow_stage",
        horizontal=True,
        label_visibility="collapsed",
    )

    with st.container(border=True):
        if selected_stage == "Text Cleaning":
            st.markdown(
                "<div class='stage-panel-head'>"
                "<h4 class='stage-panel-title'>Text Cleaning</h4>"
                "<span class='stage-chip'>Stage 01 · Noise Removal</span>"
                "</div>"
                "<p class='stage-desc'>Only letters (A–Z), digits and spaces remain.</p>",
                unsafe_allow_html=True,
            )
            pretty_table(pd.DataFrame([
                ("Lowercase conversion", "KERETA Accident", "kereta accident"),
                ("URL & mention removal", "@user u/user accident https://example.com", "accident"),
                ("Hashtag & HTML cleanup", "<b>#kemalangan</b>", "kemalangan"),
                ("Character whitelist & spacing", "accident!!! 😭   jalan", "accident jalan"),
            ], columns=["Technique", "Illustrative Input", "Illustrative Output"]), bars=False)

        elif selected_stage == "Malaya NLP":
            st.markdown(
                "<div class='stage-panel-head'>"
                "<h4 class='stage-panel-title'>Malaya NLP Normalization</h4>"
                "<span class='stage-chip'>Stage 02 · Elongation & Standard Malay</span>"
                "</div>"
                "<p class='stage-desc'>Malaya NLP standardizes informal Malay spelling when available.</p>",
                unsafe_allow_html=True,
            )

        elif selected_stage == "Custom Dictionary Mapping":
            st.markdown(
                "<div class='stage-panel-head'>"
                "<h4 class='stage-panel-title'>Custom Dictionary Mapping</h4>"
                "<span class='stage-chip'>Stage 02 · Traffic & Slang Mapping</span>"
                "</div>"
                "<p class='stage-desc'>The custom traffic dictionary maps slang and abbreviations to standard terms.</p>",
                unsafe_allow_html=True,
            )
            st.code("tak → tidak | brake → brek | eksiden → kemalangan | keta → kereta", language=None)

        elif selected_stage == "Normalized Dataset":
            st.markdown(
                "<div class='stage-panel-head'>"
                "<h4 class='stage-panel-title'>Normalized Dataset</h4>"
                "<span class='stage-chip'>RF and XLM-R</span>"
                "</div>"
                "<p class='stage-desc'>Both models use the normalized text.</p>",
                unsafe_allow_html=True,
            )

        elif selected_stage == "Word Tokenization":
            st.markdown(
                "<div class='stage-panel-head'>"
                "<h4 class='stage-panel-title'>Word Tokenization</h4>"
                "<span class='stage-chip'>Random Forest · Step 1</span>"
                "</div>"
                "<p class='stage-desc'>Each word or number becomes a token.</p>",
                unsafe_allow_html=True,
            )
            st.code("kereta | kemalangan | sebab | jalan | licin", language=None)
            if prep is not None and required.issubset(prep.columns):
                st.metric("Tokens before filtering (whitespace count)", f"{int(prep['token_count_before'].sum()):,}")

        elif selected_stage == "Stopword Removal":
            st.markdown(
                "<div class='stage-panel-head'>"
                "<h4 class='stage-panel-title'>Stopword Removal</h4>"
                "<span class='stage-chip'>Random Forest · Step 2</span>"
                "</div>"
                "<p class='stage-desc'>Malay and English stopwords are removed. Negations and accident-related terms are retained.</p>",
                unsafe_allow_html=True,
            )
            protected_terms = ['akibat', "aren't", 'banjir', 'bas', 'belum', 'bergesel', 'berhenti', 'brek', 'bukan', 'cannot', 'cant', "couldn't", 'cuai', "didn't", "don't", 'elak', 'enjin', 'gagal', 'gelap', 'hilang', 'hujan', "isn't", 'jalan', 'jambatan', 'jangan', 'kaki', 'kawalan', 'kemalangan', 'kena', 'kerana', 'kereta', 'laju', 'langgar', 'lebuh', 'licin', 'lori', 'lubang', 'mabuk', 'melanggar', 'melulu', 'memandu', 'mencilok', 'mengantuk', 'mengejut', 'mengelak', 'merempuh', 'mesej', 'motosikal', 'never', 'no', 'none', 'nor', 'not', 'orang', 'pancit', 'pandu', 'pejalan', 'pemandu', 'penunggang', 'perlanggaran', 'punca', 'raya', 'rempuh', 'rosak', 'sebab', 'selekoh', 'sempat', "shouldn't", 'simpang', 'stereng', 'tak', 'tanpa', 'tayar', 'telefon', 'terbabas', 'terbalik', 'terlanggar', 'terlelap', 'tiada', 'tidak', 'tidur', 'trafik', "wasn't", "weren't", 'without', "wouldn't"]
            tags_html = "".join(f"<span class='token-tag'>{html.escape(t)}</span>" for t in protected_terms)
            st.markdown(f"<div class='token-tags'>{tags_html}</div>", unsafe_allow_html=True)
            if prep is not None and required.issubset(prep.columns) and not prep.empty:
                before = int(prep["token_count_before"].sum())
                after = int(prep["token_count_after"].sum())
                removed = before - after
                st.markdown("<br>", unsafe_allow_html=True)
                a, b, c, d = st.columns(4)
                a.metric("Tokens before", f"{before:,}")
                b.metric("Tokens after", f"{after:,}")
                c.metric("Net reduction", f"{removed:,}")
                d.metric("Reduction rate", f"{100 * removed / before:.2f}%" if before else "N/A")

        elif selected_stage == "TF-IDF Representation":
            st.markdown(
                "<div class='stage-panel-head'>"
                "<h4 class='stage-panel-title'>TF-IDF Representation</h4>"
                "<span class='stage-chip'>Random Forest · Step 3</span>"
                "</div>"
                "<p class='stage-desc'>Unigrams and bigrams · Up to 15,000 features · Vocabulary fitting and SMOTE on training data only.</p>",
                unsafe_allow_html=True,
            )

        elif selected_stage == "Subword Tokenization":
            st.markdown(
                "<div class='stage-panel-head'>"
                "<h4 class='stage-panel-title'>Subword Tokenization</h4>"
                "<span class='stage-chip'>XLM-RoBERTa · Step 1</span>"
                "</div>"
                "<p class='stage-desc'>XLM-R uses the pretrained <code>xlm-roberta-base</code> SentencePiece tokenizer to split normalized text into subwords while retaining stopwords.</p>",
                unsafe_allow_html=True,
            )
            st.code(
                "from transformers import XLMRobertaTokenizer\n\n"
                "tokenizer = XLMRobertaTokenizer.from_pretrained('xlm-roberta-base')",
                language="python",
            )

        elif selected_stage == "Input Encoding":
            st.markdown(
                "<div class='stage-panel-head'>"
                "<h4 class='stage-panel-title'>Input Encoding</h4>"
                "<span class='stage-chip'>XLM-RoBERTa · Step 2</span>"
                "</div>"
                "<p class='stage-desc'>Subwords are encoded into padded/truncated token IDs (<code>max_length=128</code>) and wrapped into a PyTorch Dataset with labels.</p>",
                unsafe_allow_html=True,
            )
            st.code(
                "train_encodings = tokenizer(\n"
                "    X_train_text,\n"
                "    truncation=True,\n"
                "    padding=True,\n"
                "    max_length=128\n"
                ")\n\n"
                "class AccidentDataset(torch.utils.data.Dataset):\n"
                "    def __init__(self, encodings, labels):\n"
                "        self.encodings = encodings\n"
                "        self.labels = labels\n\n"
                "    def __getitem__(self, idx):\n"
                "        item = {\n"
                "            key: torch.tensor(val[idx])\n"
                "            for key, val in self.encodings.items()\n"
                "        }\n"
                "        item['labels'] = torch.tensor(self.labels[idx], dtype=torch.long)\n"
                "        return item",
                language="python",
            )

        elif selected_stage == "Contextual Representation":
            st.markdown(
                "<div class='stage-panel-head'>"
                "<h4 class='stage-panel-title'>Contextual Representation</h4>"
                "<span class='stage-chip'>XLM-RoBERTa · Step 3</span>"
                "</div>"
                "<p class='stage-desc'>Each token’s hidden representation is computed from the surrounding sentence by <code>XLMRobertaForSequenceClassification</code> and fine-tuned using class-weighted cross-entropy loss.</p>",
                unsafe_allow_html=True,
            )
            st.code(
                "model = XLMRobertaForSequenceClassification.from_pretrained(\n"
                "    'xlm-roberta-base',\n"
                "    num_labels=num_labels,\n"
                "    id2label={i: str(label) for i, label in enumerate(class_names)},\n"
                "    label2id={str(label): i for i, label in enumerate(class_names)}\n"
                ")\n\n"
                "class WeightedTrainer(Trainer):\n"
                "    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):\n"
                "        labels = inputs.pop('labels')\n"
                "        outputs = model(**inputs)\n"
                "        logits = outputs.logits\n"
                "        loss_fct = torch.nn.CrossEntropyLoss(\n"
                "            weight=class_weights.to(logits.device)\n"
                "        )\n"
                "        loss = loss_fct(logits.float().view(-1, num_labels), labels.view(-1))\n"
                "        return (loss, outputs) if return_outputs else loss",
                language="python",
            )

    if selected_stage == "Normalized Dataset":
        st.markdown("<br>", unsafe_allow_html=True)
        section("Text Normalization Outcomes")

        c_left, c_right = st.columns(2)

        norm_card_html = f"""<!DOCTYPE html>
        <html>
        <head>
        <meta charset="utf-8">
        <style>
          @import url('{FONT_URL}');
          *, *::before, *::after {{ box-sizing: border-box; }}
          html, body {{
            margin: 0; padding: 0; background: transparent !important;
            font-family: 'DM Sans', sans-serif; color: {INK};
          }}
          .card {{ position: relative; padding: 8px 12px; }}
          .hover-bar {{
            position: absolute; top: 6px; right: 8px; display: inline-flex;
            padding: 4px 6px; border-radius: 6px; background: rgba(68, 68, 68, 0.78);
            opacity: 0; transition: opacity 0.18s ease; z-index: 10;
          }}
          .card:hover .hover-bar {{ opacity: 1; }}
          .cam-btn {{
            display: inline-flex; align-items: center; justify-content: center;
            width: 26px; height: 22px; border: 0; border-radius: 4px;
            background: transparent; color: rgba(255, 255, 255, 0.9); cursor: pointer; padding: 0;
          }}
          .grid {{ display: grid; grid-template-columns: 1fr 1fr; align-items: center; gap: 14px; }}
          .donut-box {{ position: relative; width: 200px; height: 200px; margin: 0 auto; display: flex; align-items: center; justify-content: center; }}
          .donut-center {{ position: absolute; text-align: center; pointer-events: none; }}
          .donut-center b {{ display: block; font-family: 'Sora', sans-serif; font-size: 24px; font-weight: 800; color: {INK}; }}
          .donut-center span {{ display: block; font-size: 12px; color: {MUTED}; }}
          .stats {{ display: flex; flex-direction: column; gap: 16px; }}
          .stat-label {{ display: flex; align-items: center; gap: 8px; font-size: 14px; color: {SLATE}; font-weight: 600; }}
          .dot {{ width: 10px; height: 10px; border-radius: 50%; display: inline-block; }}
          .pct-changed {{ font-family: 'Sora', sans-serif; font-size: 28px; font-weight: 800; color: #0e7490; line-height: 1.15; }}
          .pct-unchanged {{ font-family: 'Sora', sans-serif; font-size: 28px; font-weight: 800; color: {INK}; line-height: 1.15; }}
          .sub-cnt {{ font-size: 13px; color: {MUTED}; }}
        </style>
        </head>
        <body>
          <div class="card">
            <div class="hover-bar">
              <button class="cam-btn" id="downloadCardPng" type="button" title="Download PNG">
                <svg width="15" height="15" viewBox="0 0 24 24" fill="currentColor"><path d="M9 4L7.17 6H4c-1.1 0-2 .9-2 2v10c0 1.1.9 2 2 2h16c1.1 0 2-.9 2-2V8c0-1.1-.9-2-2-2h-3.17L15 4H9zm3 13c-2.76 0-5-2.24-5-5s2.24-5 5-5 5 2.24 5 5-2.24 5-5 5zm0-8c-1.66 0-3 1.34-3 3s1.34 3 3 3 3-1.34 3-3-1.34-3-3-3z"/></svg>
              </button>
            </div>
            <div class="grid">
              <div class="donut-box">
                <svg id="donutSvg" width="200" height="200" viewBox="0 0 200 200">
                  <g id="donutSlices" transform="translate(100, 100)"></g>
                </svg>
                <div class="donut-center"><b>{norm_total:,}</b><span>Total records</span></div>
              </div>
              <div class="stats">
                <div>
                  <div class="stat-label"><span class="dot" style="background:{CYAN};"></span>Changed</div>
                  <div class="pct-changed">{norm_rate:.2f}%</div>
                  <div class="sub-cnt">{norm_changed:,} records</div>
                </div>
                <div>
                  <div class="stat-label"><span class="dot" style="background:#94a3b8;"></span>Unchanged</div>
                  <div class="pct-unchanged">{unchanged_rate:.2f}%</div>
                  <div class="sub-cnt">{norm_unchanged:,} records</div>
                </div>
              </div>
            </div>
          </div>
          <script>
            const totalVal = {norm_total}, changedVal = {norm_changed}, unchangedVal = {norm_unchanged};
            const rOuter = 90, rInner = 60, g = document.getElementById("donutSlices");
            function polar(r, deg) {{ const rad = (deg - 90) * Math.PI / 180; return {{ x: r * Math.cos(rad), y: r * Math.sin(rad) }}; }}
            function arc(rIn, rOut, s, e) {{
              if (e - s >= 359.99) e = s + 359.99;
              const la = (e - s) > 180 ? 1 : 0;
              const p1 = polar(rOut, s), p2 = polar(rOut, e), p3 = polar(rIn, e), p4 = polar(rIn, s);
              return `M ${{p1.x.toFixed(2)}} ${{p1.y.toFixed(2)}} A ${{rOut}} ${{rOut}} 0 ${{la}} 1 ${{p2.x.toFixed(2)}} ${{p2.y.toFixed(2)}} L ${{p3.x.toFixed(2)}} ${{p3.y.toFixed(2)}} A ${{rIn}} ${{rIn}} 0 ${{la}} 0 ${{p4.x.toFixed(2)}} ${{p4.y.toFixed(2)}} Z`;
            }}
            const split = totalVal > 0 ? (changedVal / totalVal) * 360 : 0;
            [{{ s: 0, e: split, c: "{CYAN}" }}, {{ s: split, e: 360, c: "#cbd5e1" }}].forEach(sl => {{
              if (sl.e > sl.s) {{
                const p = document.createElementNS("http://www.w3.org/2000/svg", "path");
                p.setAttribute("d", arc(rInner, rOuter, sl.s, sl.e)); p.setAttribute("fill", sl.c); g.appendChild(p);
              }}
            }});
            document.getElementById("downloadCardPng").addEventListener("click", () => {{
              const c = document.createElement("canvas"); c.width = 1200; c.height = 500;
              const ctx = c.getContext("2d"); ctx.scale(2, 2);
              ctx.fillStyle = "#ffffff"; ctx.fillRect(0, 0, 600, 250);
              const sr = -Math.PI / 2, er = sr + (split * Math.PI) / 180;
              ctx.beginPath(); ctx.arc(130, 125, 88, sr, er); ctx.arc(130, 125, 58, er, sr, true); ctx.closePath(); ctx.fillStyle = "{CYAN}"; ctx.fill();
              ctx.beginPath(); ctx.arc(130, 125, 88, er, sr + Math.PI * 2); ctx.arc(130, 125, 58, sr + Math.PI * 2, er, true); ctx.closePath(); ctx.fillStyle = "#cbd5e1"; ctx.fill();
              ctx.textAlign = "center"; ctx.fillStyle = "{INK}"; ctx.font = "800 22px Sora, sans-serif"; ctx.fillText(totalVal.toLocaleString(), 130, 122);
              ctx.fillStyle = "{MUTED}"; ctx.font = "500 12px 'DM Sans', sans-serif"; ctx.fillText("Total records", 130, 140);
              ctx.textAlign = "left"; ctx.fillStyle = "#0e7490"; ctx.font = "800 24px Sora, sans-serif"; ctx.fillText("{norm_rate:.2f}%", 270, 95);
              ctx.fillStyle = "{MUTED}"; ctx.font = "400 13px 'DM Sans', sans-serif"; ctx.fillText("Changed (" + changedVal.toLocaleString() + ")", 270, 115);
              ctx.fillStyle = "{INK}"; ctx.font = "800 24px Sora, sans-serif"; ctx.fillText("{unchanged_rate:.2f}%", 270, 165);
              ctx.fillStyle = "{MUTED}"; ctx.font = "400 13px 'DM Sans', sans-serif"; ctx.fillText("Unchanged (" + unchangedVal.toLocaleString() + ")", 270, 185);
              const a = document.createElement("a"); a.download = "normalization_change_analysis.png"; a.href = c.toDataURL("image/png"); a.click();
            }});
          </script>
        </body>
        </html>
        """

        qual_card_html = f"""<!DOCTYPE html>
        <html>
        <head>
        <meta charset="utf-8">
        <style>
          @import url('{FONT_URL}');
          *, *::before, *::after {{ box-sizing: border-box; }}
          html, body {{
            margin: 0; padding: 0; background: transparent !important;
            font-family: 'DM Sans', sans-serif; color: {INK};
          }}
          .card {{ position: relative; padding: 8px 12px; }}
          .grid {{ display: grid; grid-template-columns: 1fr 1fr; align-items: center; gap: 14px; }}
          .donut-box {{ position: relative; width: 200px; height: 200px; margin: 0 auto; display: flex; align-items: center; justify-content: center; }}
          .donut-center {{ position: absolute; text-align: center; pointer-events: none; }}
          .donut-center b {{ display: block; font-family: 'Sora', sans-serif; font-size: 24px; font-weight: 800; color: {INK}; }}
          .donut-center span {{ display: block; font-size: 12px; color: {MUTED}; }}
          .stats {{ display: flex; flex-direction: column; gap: 10px; }}
          .stat-label {{ display: flex; align-items: center; gap: 7px; font-size: 13px; color: {SLATE}; font-weight: 600; }}
          .dot {{ width: 9px; height: 9px; border-radius: 50%; display: inline-block; }}
          .pct-c {{ font-family: 'Sora', sans-serif; font-size: 22px; font-weight: 800; color: #0e7490; line-height: 1.1; }}
          .pct-p {{ font-family: 'Sora', sans-serif; font-size: 22px; font-weight: 800; color: #b45309; line-height: 1.1; }}
          .pct-o {{ font-family: 'Sora', sans-serif; font-size: 20px; font-weight: 800; color: {INK}; line-height: 1.1; }}
          .sub-cnt {{ font-size: 12px; color: {MUTED}; }}
        </style>
        </head>
        <body>
          <div class="card">
            <div class="grid">
              <div class="donut-box">
                <svg id="qSvg" width="200" height="200" viewBox="0 0 200 200">
                  <g id="qSlices" transform="translate(100, 100)"></g>
                </svg>
                <div class="donut-center"><b>100</b><span>Sampled</span></div>
              </div>
              <div class="stats">
                <div>
                  <div class="stat-label"><span class="dot" style="background:{CYAN};"></span>Correct</div>
                  <div class="pct-c">61% <span class="sub-cnt">(61)</span></div>
                </div>
                <div>
                  <div class="stat-label"><span class="dot" style="background:{AMBER};"></span>Partially Correct</div>
                  <div class="pct-p">33% <span class="sub-cnt">(33)</span></div>
                </div>
                <div>
                  <div class="stat-label"><span class="dot" style="background:#cbd5e1;"></span>Incorrect</div>
                  <div class="pct-o">6% <span class="sub-cnt">(6)</span></div>
                </div>
              </div>
            </div>
          </div>
          <script>
            const rO = 90, rI = 60, qg = document.getElementById("qSlices");
            function pol(r, deg) {{ const rad = (deg - 90) * Math.PI / 180; return {{ x: r * Math.cos(rad), y: r * Math.sin(rad) }}; }}
            function dArc(rIn, rOut, s, e) {{
              if (e - s >= 359.99) e = s + 359.99;
              const la = (e - s) > 180 ? 1 : 0;
              const p1 = pol(rOut, s), p2 = pol(rOut, e), p3 = pol(rIn, e), p4 = pol(rIn, s);
              return `M ${{p1.x.toFixed(2)}} ${{p1.y.toFixed(2)}} A ${{rOut}} ${{rOut}} 0 ${{la}} 1 ${{p2.x.toFixed(2)}} ${{p2.y.toFixed(2)}} L ${{p3.x.toFixed(2)}} ${{p3.y.toFixed(2)}} A ${{rIn}} ${{rIn}} 0 ${{la}} 0 ${{p4.x.toFixed(2)}} ${{p4.y.toFixed(2)}} Z`;
            }}
            const a1 = 61 * 3.6, a2 = a1 + 33 * 3.6;
            [{{ s: 0, e: a1, c: "{CYAN}" }}, {{ s: a1, e: a2, c: "{AMBER}" }}, {{ s: a2, e: 360, c: "#cbd5e1" }}].forEach(sl => {{
              if (sl.e > sl.s) {{
                const p = document.createElementNS("http://www.w3.org/2000/svg", "path");
                p.setAttribute("d", dArc(rI, rO, sl.s, sl.e)); p.setAttribute("fill", sl.c); qg.appendChild(p);
              }}
            }});
          </script>
        </body>
        </html>
        """

        with c_left:
            with st.container(border=True):
                st.markdown("**Normalization Change Rate**")
                components.html(norm_card_html, height=225, scrolling=False)
        with c_right:
            with st.container(border=True):
                st.markdown("**Manual Normalization Assessment (n = 100)**")
                components.html(qual_card_html, height=225, scrolling=False)

        st.markdown("<br>", unsafe_allow_html=True)
        section("Label Validation Results")
        c1, c2, c3 = st.columns(3)
        c1.metric("Manually reviewed records", "250")
        c2.metric("Percentage agreement", "78%")
        c3.metric("Cohen's Kappa", "0.629")

    elif selected_stage == "Custom Dictionary Mapping":
        st.markdown("<br>", unsafe_allow_html=True)
        section("Text Normalization Examples")
        st.caption("Bold text shows changes after normalization.")
        if norm_ready:
            selected_pairs = [
                ('dia tak brake dia ke kanan terus', 'dia tidak brek dia ke kanan terus'),
                ('tak jaga jarak bila kereta depan dah eksiden tak cukup jarak nak elak pastu panik', 'tidak jaga jarak bila kereta depan dah kemalangan tidak cukup jarak hendak elak pastu panik'),
                ('tak berbaloi menghadap jem harini sebab dia accident masuk longkang', 'tidak berbaloi menghadap kesesakan harini sebab dia kemalangan masuk longkang'),
                ('will motor blame car in emergency lane hmm', 'will motosikal blame car in emergency lane hmm'),
                ('tak guna gak kalau diorang boleh bawak keta sambil mabuk ingat diorang kesah ke pasal lesen kereta', 'tidak guna juga kalau diorang boleh bawa kereta sambil mabuk ingat diorang kesah ke sebab lesen kereta'),
                ('real accident also look like ai jalan lurus pon boleh eksiden', 'real kemalangan also look like ai jalan lurus pon boleh kemalangan'),
                ('tolong la bagi hukuman berat kat driver yg mcm ni membahayakan nyawa orang lain', 'tolong la bagi hukuman berat dekat driver yang macam ni membahayakan nyawa orang lain'),
                ('week in week out asyik ada kemalangan langgar stationary vehicle kat plus highway pls be careful gais', 'week in week out asyik ada kemalangan langgar stationary vehicle kat plus highway pls be careful gais'),
                ('pompuan kalau bawak kete abis lebar jalan die sapu buat racing line', 'pompuan kalau bawa kereta abis lebar jalan die sapu buat racing line'),
                ('yg wanita mabuk accident semalam dapat sehari je penjara undang2 cam gampang', 'yang wanita mabuk kemalangan semalam dapat sehari sahaja penjara undang2 macam gampang'),
            ]
            available_pairs = set(valid_norm.loc[changed_mask, ["cleaned_text", "normalized_text"]].itertuples(index=False, name=None))
            examples = [pair for pair in selected_pairs if pair in available_pairs]

            def highlight_changes(before, after):
                left, right = before.split(), after.split()
                left_html, right_html = [], []
                for tag, i, j, k, l in SequenceMatcher(None, left, right, autojunk=False).get_opcodes():
                    a = html.escape(" ".join(left[i:j]))
                    b = html.escape(" ".join(right[k:l]))
                    if tag != "equal":
                        a = f"<strong>{a}</strong>" if a else ""
                        b = f"<strong>{b}</strong>" if b else ""
                    if a: left_html.append(a)
                    if b: right_html.append(b)
                return " ".join(left_html), " ".join(right_html)

            if examples:
                tbl = "<table class='manglish-table'><thead><tr><th>Before Normalization</th><th>After Normalization</th></tr></thead><tbody>"
                for before, after in examples:
                    left, right = highlight_changes(before, after)
                    tbl += f"<tr><td>{left}</td><td>{right}</td></tr>"
                st.markdown(tbl + "</tbody></table>", unsafe_allow_html=True)
            else:
                st.info("The selected examples were not found in the current workbook.")
        else:
            st.info("Actual examples require data/normalization_comparison.xlsx with cleaned_text and normalized_text columns.")

    elif selected_stage == "TF-IDF Representation":
        st.markdown("<br>", unsafe_allow_html=True)
        section("Top Matched Keywords by Cause Category")
        kw_causes = ["All Causes"]
        if not feature_data["keywords"].empty:
            first_c = feature_data["keywords"].columns[0]
            uniq_c = [normalize_label(x) for x in feature_data["keywords"][first_c].dropna().unique().tolist()]
            kw_causes += list(dict.fromkeys(uniq_c))

        chosen_kw_cause = st.selectbox("Filter keywords by Accident Cause", options=kw_causes, key="kw_cause_filter")
        show_merged_keywords_table(feature_data["keywords"], selected_cause=chosen_kw_cause, height=380)

    # --- Step-by-Step Record Inspector (Branch-aware Step 4 + active stage highlight) ---
    st.markdown("<br>", unsafe_allow_html=True)
    section("Step-by-Step Text Transformation")
    if prep is not None and required.issubset(prep.columns) and not prep.empty:
        valid = prep.dropna(subset=list(required)).copy()
        fc1, fc2 = st.columns([1, 1])
        with fc1:
            platform = st.selectbox("Platform", ["All platforms"] + sorted(valid["platform"].dropna().astype(str).unique().tolist()), key="prep_platform") if "platform" in valid else "All platforms"
        with fc2:
            changed_only = st.checkbox("Changed by normalization only", value=True, key="prep_changed")

        pool = valid if platform == "All platforms" else valid[valid["platform"].astype(str) == platform]
        if changed_only:
            pool = pool[pool["cleaned_text"].astype(str) != pool["normalized_text"].astype(str)]
        pool = select_transformation_records(pool)
        if not pool.empty:
            idx = st.selectbox("Select record", pool.index.tolist(), format_func=lambda i: f"Record {i+1}: {str(pool.loc[i, 'combined_text'])[:85]}", key="prep_record")
            record = pool.loc[idx]
            st.caption("Bold marks additions or edits. Strikethrough marks removed text. Highlighted card matches the selected workflow stage.")

            xlmr_stages = {"Subword Tokenization", "Input Encoding", "Contextual Representation"}
            is_xlmr_branch = selected_stage in xlmr_stages

            # Build Step 4 dynamically based on whether RF or XLM-R branch is active
            norm_str = str(record["normalized_text"])
            if is_xlmr_branch:
                subword_tokens = ["<s>"] + [f"▁{w}" for w in norm_str.split()] + ["</s>"]
                step4_title = "Subword input for XLM-R (from Step 3 normalized_text)"
                step4_badge = "XLM-RoBERTa · max_length=128"
                step4_accent = VIOLET
                step4_body = " ".join(subword_tokens)
                step3_next_label = "Subword tokenize & encode (stopwords retained)"
            else:
                step4_title = "Filtered tokens for RF"
                step4_badge = "Random Forest · TF-IDF input"
                step4_accent = INK
                step4_body = str(record["tokenized_text"])
                step3_next_label = "Word tokenize & filter stopwords"

            stage_to_steps = {
                "Text Cleaning": {"2"},
                "Custom Dictionary Mapping": {"3"},
                "Malaya NLP": {"3"},
                "Normalized Dataset": {"3"},
                "Word Tokenization": {"4"},
                "Stopword Removal": {"4"},
                "TF-IDF Representation": {"4"},
                "Subword Tokenization": {"4"},
                "Input Encoding": {"4"},
                "Contextual Representation": {"4"},
            }
            active_steps = stage_to_steps.get(selected_stage, set())

            with st.container(border=True):
                steps = [
                    ("1", "Original combined text", "Raw input", CYAN, str(record["combined_text"]), "Remove noise"),
                    ("2", "Cleaned text", "Stage 01", AMBER, str(record["cleaned_text"]), "Standardize Malay & Manglish"),
                    ("3", "Normalized text", "Shared input (RF & XLM-R)", VIOLET, norm_str, step3_next_label),
                    ("4", step4_title, step4_badge, step4_accent, step4_body, None),
                ]
                flow_parts = ["<div class='tx-flow'>"]
                previous = None
                for num_txt, step_title, badge_txt, accent_col, body_txt, next_label in steps:
                    if num_txt == "4" and is_xlmr_branch:
                        rendered = html.escape(body_txt)
                        change_note = "<div style='margin-top:8px;font-size:12px;color:#64748b'>XLM-R skips RF stopword removal and encodes directly from <code>normalized_text</code>.</div>"
                    else:
                        rendered = html.escape(body_txt)
                        change_note = ""
                        if previous is not None:
                            rendered, removed = transformation_diff(previous, body_txt)
                            if removed:
                                old = " ".join(html.escape(t) for t in removed)
                                change_note = f"<div style='margin-top:8px;font-size:12px;color:#64748b'>Removed or replaced: <del><strong>{old}</strong></del></div>"
                            elif previous == body_txt:
                                change_note = "<div style='margin-top:8px;font-size:12px;color:#64748b'>No text changes</div>"
                            elif previous.split() == body_txt.split():
                                change_note = "<div style='margin-top:8px;font-size:12px;color:#64748b'>Whitespace changed</div>"
                    previous = body_txt

                    is_active = num_txt in active_steps
                    card_style = (
                        f"--accent:{accent_col};"
                        + (
                            f"background:color-mix(in srgb, {accent_col} 7%, white);"
                            f"border-color:{accent_col};"
                            f"box-shadow:0 0 0 3px color-mix(in srgb, {accent_col} 18%, transparent), 0 12px 24px -16px rgba(15,23,42,.28);"
                            if is_active
                            else "opacity:0.72;"
                        )
                    )
                    active_pill = (
                        f"<span style='font-size:11px;font-weight:700;color:#fff;background:{accent_col};padding:3px 9px;border-radius:999px;'>Active stage</span>"
                        if is_active
                        else ""
                    )

                    flow_parts.append(
                        f"<div class='tx-step' style='{card_style}'>"
                        f"<div class='tx-step-head'>"
                        f"<div class='tx-step-left'><span class='tx-num'>{num_txt}</span><span class='tx-title'>{html.escape(step_title)}</span>{active_pill}</div>"
                        f"<span class='tx-tag'>{html.escape(badge_txt)}</span>"
                        f"</div>"
                        f"<div class='tx-body'>{rendered}</div>{change_note}"
                        f"</div>"
                    )
                    if next_label:
                        flow_parts.append(
                            f"<div class='tx-connector'><span>↓</span> {html.escape(next_label)}</div>"
                        )
                flow_parts.append("</div>")
                st.markdown("".join(flow_parts), unsafe_allow_html=True)

                if is_xlmr_branch:
                    a, b, c = st.columns(3)
                    a.metric("Normalized word count", len(norm_str.split()))
                    b.metric("Special tokens added", "2 (<s>, </s>)")
                    c.metric("Max sequence length", "128 tokens")
                else:
                    a, b, c = st.columns(3)
                    a.metric("Tokens before (RF)", int(record["token_count_before"]))
                    b.metric("Tokens after (RF)", int(record["token_count_after"]))
                    c.metric("Net token reduction", int(record["tokens_removed"]))
        else:
            st.info("No short, sufficiently relevant and distinct records match these filters. Try another platform or disable the normalization-change filter.")
    else:
        st.info("Add data/tokenized_stopped_dataset.xlsx to display actual transformations and token statistics.")


# ============================================================
# TAB 3: MODEL PERFORMANCE
# ============================================================
with tab_models:
    section("Test Results")
    st.caption("3,230 test records per model · Scores measured against dataset labels.")
    st.caption("Earlier XLM-R experiments used the test records for model selection.")
    summary_specs = [
        ("Highest Accuracy", "Accuracy", CYAN),
        ("Highest Macro F1", "F1 (Macro)", AMBER),
        ("Highest Weighted F1", "F1 (Weighted)", VIOLET),
    ]
    summary_cols = st.columns(3)
    for col, (card_title, metric_key, accent) in zip(summary_cols, summary_specs):
        winner = max(
            all_models,
            key=lambda m: float(m.get("metrics", {}).get(metric_key, float("-inf"))),
        )
        score_val = float(winner["metrics"][metric_key])
        model_label = html.escape(winner["name"])
        prep_label = html.escape(clean_model_name(winner.get("preprocessing", "")))
        sub_line = f"{html.escape(winner.get('family', ''))} · {prep_label}".strip(" ·")

        with col:
            st.markdown(
                f"""
                <div style="
                    background: rgba(255, 255, 255, 0.82);
                    backdrop-filter: blur(12px);
                    border: 1px solid #ffffff;
                    border-top: 5px solid {accent};
                    border-radius: 22px;
                    padding: 22px 24px;
                    box-shadow: 0 18px 40px -18px rgba(15, 23, 42, 0.22);
                    height: 100%;
                ">
                  <div style="font-size: 0.92rem; font-weight: 700; color: {MUTED}; margin-bottom: 10px;">
                    {html.escape(card_title)}
                  </div>
                  <div style="font-family: 'Sora', sans-serif; font-size: 2.15rem; font-weight: 800; color: {INK}; line-height: 1.1; margin-bottom: 12px;">
                    {score_val:.2f}%
                  </div>
                  <div style="font-family: 'Sora', sans-serif; font-size: 1rem; font-weight: 700; color: {INK}; line-height: 1.35;">
                    {model_label}
                  </div>
                  <div style="font-size: 0.88rem; color: {MUTED}; margin-top: 4px;">
                    {sub_line}
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<br>", unsafe_allow_html=True)

    view = st.radio("Comparison view", ["All Models", "Random Forest (RF)", "XLM-RoBERTa (XLM-R)"], horizontal=True)
    st.markdown("<br>", unsafe_allow_html=True)

    if view == "Random Forest (RF)" and not rf_models:
        st.info("No Random Forest results available.")
    elif view == "XLM-RoBERTa (XLM-R)" and not xlmr_models:
        st.info("No XLM-RoBERTa results available.")
    elif view == "Random Forest (RF)":
        section("RF + TF-IDF · Baseline and Tuned Models")
        st.caption("Five-fold cross-validation on 12,920 training records.")
        show_comparison(rf_models)
        section("Detailed Analysis")
        name = st.selectbox("Select Random Forest model", [m["name"] for m in rf_models])
        m = next(x for x in rf_models if x["name"] == name)
        c1, c2 = st.columns(2)
        with c1: show_confusion_matrix(m)
        with c2:
            with st.container(border=True):
                st.markdown("#### Classification Report by Cause Category")
                show_classification_report(m)
                if "hyperparameters" in m:
                    st.markdown("#### Model Configuration")
                    hp = m["hyperparameters"]
                    cfg_rows = [
                        {"Setting": "Number of Trees", "Value": str(hp.get("n_estimators", "Default"))},
                        {"Setting": "Maximum Depth", "Value": str(hp.get("max_depth") or "Unlimited")},
                        {"Setting": "Minimum Split Samples", "Value": str(hp.get("min_samples_split", "Default"))},
                        {"Setting": "Minimum Leaf Samples", "Value": str(hp.get("min_samples_leaf", "Default"))},
                        {"Setting": "Bootstrap Sampling", "Value": "Yes" if hp.get("bootstrap", True) else "No"},
                    ]
                    pretty_table(pd.DataFrame(cfg_rows), bars=False)

    elif view == "XLM-RoBERTa (XLM-R)":
        selected = max(validation_models, key=lambda row: row["metrics"]["F1 (Weighted)"])
        lr = selected["learning_rate"]
        section("1. XLM-R Validation Results")
        st.caption("11,305 training records · 1,615 validation records · 6 epochs.")
        show_comparison(validation_models)
        st.caption(f"Selected learning rate **{lr}** · Validation Weighted F1 **{selected['metrics']['F1 (Weighted)']:.2f}%**")
        names = [row["name"] for row in validation_models]
        name = st.selectbox("Validation model to inspect", names, index=names.index(selected["name"]))
        inspected = next(row for row in validation_models if row["name"] == name)
        v1, v2 = st.columns(2)
        with v1:
            show_confusion_matrix(inspected)
        with v2:
            with st.container(border=True):
                st.markdown("#### Classification Report by Cause Category")
                show_classification_report(inspected)

        st.divider()
        section(f"2. XLM-R Test Results · {lr}")
        m = next((row for row in xlmr_models if row.get("learning_rate") == lr), None)
        if m is None:
            st.warning(f"No XLM-R test results found for learning rate {lr}.")
            st.stop()

        scores = pd.DataFrame([m["metrics"]])
        pretty_table(scores, bars={k: (0, 100) for k in scores.columns}, fmt={k: "{:.2f}%" for k in scores.columns})
        section("Test results by cause")
        c1, c2 = st.columns(2)
        with c1:
            show_confusion_matrix(m)
        with c2:
            with st.container(border=True):
                st.markdown("#### Classification Report by Cause Category")
                show_classification_report(m)
                st.markdown("#### XLM-R Model Configuration")
                hp = m.get("hyperparameters", {})
                cfg_rows = [
                    {"Setting": "Architecture", "Value": "xlm-roberta-base"},
                    {"Setting": "Learning Rate", "Value": str(m.get("learning_rate", lr))},
                    {"Setting": "Training Epochs", "Value": str(hp.get("epochs", hp.get("num_train_epochs", 6)))},
                    {"Setting": "Batch Size", "Value": str(hp.get("batch_size", hp.get("per_device_train_batch_size", 16)))},
                    {"Setting": "Gradient Accumulation Steps", "Value": str(hp.get("gradient_accumulation_steps", 8))},
                    {"Setting": "Effective Batch Size", "Value": str(hp.get("effective_batch_size", 128))},
                ]
                pretty_table(pd.DataFrame(cfg_rows), bars=False)

    else:
        section("RF and XLM-R Test Results")

        show_comparison(all_models)
        section("Best Model by Evaluation Metric")
        rows = []
        for metric in ["Accuracy", "Precision (Weighted)", "Recall (Weighted)", "F1 (Macro)", "F1 (Weighted)"]:
            w = max(all_models, key=lambda m: m["metrics"][metric])
            rows.append({"Metric": metric, "Best Model": w["name"], "Score (%)": w["metrics"][metric]})
        pretty_table(pd.DataFrame(rows), bars={"Score (%)": (0, 100)}, fmt={"Score (%)": "{:.2f}%"})
        section("Test results by cause")
        name = st.selectbox("Select model to inspect", [m["name"] for m in all_models])
        m = next(x for x in all_models if x["name"] == name)
        c1, c2 = st.columns([1.2, 1])
        with c1: show_confusion_matrix(m)
        with c2:
            with st.container(border=True):
                st.markdown("#### Classification Report by Cause Category")
                show_classification_report(m)
