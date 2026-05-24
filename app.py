"""
app.py
------
Main entry point for the Airbnb Fairness Auditor Streamlit app.

Run with:  streamlit run app.py
"""

import streamlit as st
import os, sys, time
sys.path.append(os.path.dirname(__file__))

# ── Page Config (MUST be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title="Airbnb Fairness Auditor",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Inject global CSS ─────────────────────────────────────────────────────────
def load_css():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@0,700;0,900;1,700&family=DM+Sans:wght@300;400;500;600&family=JetBrains+Mono:wght@400;600&display=swap');

    /* ── Global Reset ── */
    .stApp { background: #08080f; }
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }

    /* ── Hide Streamlit chrome ── */
    #MainMenu, footer { visibility: hidden; }
    [data-testid="stToolbar"] { visibility: hidden; }
    [data-testid="stHeader"] { background: transparent; }
    /* Keep sidebar controls usable across old and current Streamlit versions. */
    [data-testid="stExpandSidebarButton"],
    [data-testid="stSidebarCollapsedControl"],
    [data-testid="collapsedControl"] {
        display: flex !important;
        visibility: visible !important;
        position: fixed !important;
        top: 0.75rem !important;
        left: 0.75rem !important;
        z-index: 1000000 !important;
        background-color: #ff4757 !important;
        border-radius: 0 8px 8px 0 !important;
        padding: 8px 4px !important;
        opacity: 1 !important;
    }
    [data-testid="stExpandSidebarButton"],
    [data-testid="stSidebarCollapsedControl"] button,
    [data-testid="stSidebarCollapseButton"] button,
    [data-testid="collapsedControl"] button {
        display: flex !important;
        visibility: visible !important;
        opacity: 1 !important;
        color: white !important;
    }
    [data-testid="stExpandSidebarButton"] svg,
    [data-testid="stSidebarCollapsedControl"] svg,
    [data-testid="stSidebarCollapseButton"] svg,
    [data-testid="collapsedControl"] svg {
        fill: white !important;
        color: white !important;
    }
    [data-testid="stSidebarCollapseButton"] {
        display: flex !important;
        visibility: visible !important;
        opacity: 1 !important;
    }
    .block-container { padding-top: 1rem; padding-bottom: 2rem; }

    /* ── Sidebar ── */
    [data-testid="stSidebar"] {
        background: #0d0d16 !important;
        border-right: 1px solid rgba(255,255,255,0.05);
    }
    [data-testid="stSidebar"] .stMarkdown h3 {
        font-family: 'Playfair Display', serif;
        color: #ff4757;
    }

    /* ── Metric cards ── */
    [data-testid="stMetric"] {
        background: #111118;
        border: 1px solid rgba(255,255,255,0.06);
        border-radius: 12px;
        padding: 1rem 1.2rem;
    }
    [data-testid="stMetricLabel"] { color: #7070aa !important; font-size: 0.75rem; letter-spacing: 0.08em; text-transform: uppercase; }
    [data-testid="stMetricValue"] { color: #f0f0f5 !important; font-family: 'JetBrains Mono', monospace; font-size: 1.8rem !important; }
    [data-testid="stMetricDelta"] { font-family: 'JetBrains Mono', monospace; }

    /* ── Section header style ── */
    .section-header {
        font-family: 'Playfair Display', serif;
        font-size: 2.4rem;
        font-weight: 900;
        color: #f0f0f5;
        line-height: 1.1;
        margin-bottom: 0.3rem;
    }
    .section-sub {
        color: #7070aa;
        font-size: 0.9rem;
        letter-spacing: 0.04em;
        margin-bottom: 1.5rem;
    }

    /* ── Cards ── */
    .card {
        background: #111118;
        border: 1px solid rgba(255,255,255,0.06);
        border-radius: 16px;
        padding: 1.5rem;
        margin-bottom: 1rem;
    }
    .card-red  { border-left: 3px solid #ff4757; }
    .card-amber{ border-left: 3px solid #ffa502; }
    .card-green{ border-left: 3px solid #2ed573; }
    .card-blue { border-left: 3px solid #1e90ff; }

    /* ── Tags ── */
    .tag {
        display: inline-block;
        padding: 0.2rem 0.7rem;
        border-radius: 50px;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        margin-right: 0.4rem;
    }
    .tag-red   { background: rgba(255,71,87,0.15);  color: #ff4757; }
    .tag-amber { background: rgba(255,165,2,0.15);  color: #ffa502; }
    .tag-green { background: rgba(46,213,115,0.15); color: #2ed573; }
    .tag-blue  { background: rgba(30,144,255,0.15); color: #1e90ff; }

    /* ── Buttons ── */
    .stButton > button {
        background: linear-gradient(135deg, #ff4757, #c0392b) !important;
        color: white !important;
        border: none !important;
        border-radius: 8px !important;
        font-family: 'DM Sans', sans-serif !important;
        font-weight: 600 !important;
        letter-spacing: 0.03em !important;
        padding: 0.6rem 1.5rem !important;
        transition: all 0.2s !important;
    }
    .stButton > button:hover {
        transform: translateY(-1px) !important;
        box-shadow: 0 8px 25px rgba(255,71,87,0.3) !important;
    }

    /* ── Tabs ── */
    .stTabs [data-baseweb="tab-list"] {
        background: #111118;
        border-radius: 10px;
        padding: 4px;
        gap: 4px;
        border: 1px solid rgba(255,255,255,0.06);
    }
    .stTabs [data-baseweb="tab"] {
        color: #7070aa !important;
        font-family: 'DM Sans', sans-serif;
        font-weight: 500;
        border-radius: 8px !important;
    }
    .stTabs [aria-selected="true"] {
        background: #ff4757 !important;
        color: white !important;
    }

    /* ── Inputs ── */
    .stSelectbox > div > div,
    .stNumberInput > div > div > input,
    .stSlider { color: #f0f0f5; }

    /* ── Plotly charts dark bg ── */
    .js-plotly-plot { border-radius: 12px; overflow: hidden; }

    /* ── Hero banner ── */
    .hero-banner {
        background: linear-gradient(135deg, #0d0d16 0%, #1a0a12 50%, #0a0f1a 100%);
        border: 1px solid rgba(255,71,87,0.15);
        border-radius: 20px;
        padding: 3rem 2.5rem;
        margin-bottom: 2rem;
        position: relative;
        overflow: hidden;
    }
    .hero-banner::before {
        content: '';
        position: absolute;
        top: -50%;
        right: -20%;
        width: 500px;
        height: 500px;
        background: radial-gradient(circle, rgba(255,71,87,0.08) 0%, transparent 70%);
        pointer-events: none;
    }
    .hero-title {
        font-family: 'Playfair Display', serif;
        font-size: clamp(2rem, 4vw, 3.5rem);
        font-weight: 900;
        color: #f0f0f5;
        line-height: 1.05;
        margin: 0 0 0.8rem;
    }
    .hero-title span { color: #ff4757; }
    .hero-subtitle {
        color: #7070aa;
        font-size: 1rem;
        line-height: 1.6;
        max-width: 600px;
    }
    .hero-stat {
        font-family: 'JetBrains Mono', monospace;
        font-size: 2.8rem;
        font-weight: 600;
        color: #ff4757;
    }
    .hero-stat-label {
        color: #5050aa;
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.1em;
    }

    /* ── Bias verdict box ── */
    .verdict-box {
        background: linear-gradient(135deg, rgba(255,71,87,0.12), rgba(255,71,87,0.04));
        border: 1px solid rgba(255,71,87,0.3);
        border-radius: 14px;
        padding: 1.5rem;
        text-align: center;
    }
    .verdict-box.safe {
        background: linear-gradient(135deg, rgba(46,213,115,0.12), rgba(46,213,115,0.04));
        border-color: rgba(46,213,115,0.3);
    }

    /* ── Number display ── */
    .big-number {
        font-family: 'JetBrains Mono', monospace;
        font-size: 3rem;
        font-weight: 700;
        line-height: 1;
    }
    .red   { color: #ff4757; }
    .amber { color: #ffa502; }
    .green { color: #2ed573; }
    .blue  { color: #1e90ff; }

    /* ── Divider ── */
    hr { border-color: rgba(255,255,255,0.06) !important; }

    /* ── Progress bar ── */
    .stProgress > div > div { background: #ff4757 !important; }

    /* ── Table ── */
    .stDataFrame { background: #111118; border-radius: 12px; }
    </style>
    """, unsafe_allow_html=True)


load_css()

# ── Sidebar Navigation ────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='padding: 1rem 0 1.5rem;'>
        <div style='font-family:"Playfair Display",serif; font-size:1.3rem; font-weight:900; color:#f0f0f5; line-height:1.1;'>
            ⚖️ Fairness<br><span style='color:#ff4757;'>Auditor</span>
        </div>
        <div style='color:#5050aa; font-size:0.72rem; letter-spacing:0.08em; text-transform:uppercase; margin-top:0.4rem;'>
            Airbnb · NYC · 2024
        </div>
    </div>
    <hr style='border-color:rgba(255,255,255,0.06); margin:0 0 1.2rem;'>
    """, unsafe_allow_html=True)

    page = st.radio(
        "Navigate",
        ["🏠 Home", "📊 Audit Dashboard", "🔍 SHAP Explorer", "🎯 Price Predictor", "📖 Methodology"],
        label_visibility="collapsed"
    )

    st.markdown("""
    <hr style='border-color:rgba(255,255,255,0.06); margin:1.5rem 0 1rem;'>
    <div style='color:#404060; font-size:0.7rem; line-height:1.6;'>
        Built by a Data Scientist<br>
        who believes ML has<br>
        <span style='color:#ff4757;'>consequences.</span>
    </div>
    """, unsafe_allow_html=True)

# ── Model Loading ─────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def get_artifacts():
    """Load or train model artifacts (cached across sessions)."""
    from utils.model_trainer import load_artifacts, train_model, save_artifacts
    from utils.data_generator import load_or_generate

    artifacts = load_artifacts()
    if artifacts is None:
        with st.spinner("🤖 Training model for the first time... (~60s)"):
            df = load_or_generate()
            results = train_model(df)
            save_artifacts(results)
            artifacts = load_artifacts()
    return artifacts

# ── Page Routing ──────────────────────────────────────────────────────────────
page_name = page.split(" ", 1)[1].strip()

if page_name == "Home":
    from views import home
    home.render(get_artifacts)

elif page_name == "Audit Dashboard":
    from views import dashboard
    dashboard.render(get_artifacts)

elif page_name == "SHAP Explorer":
    from views import shap_page
    shap_page.render(get_artifacts)

elif page_name == "Price Predictor":
    from views import predictor
    predictor.render(get_artifacts)

elif page_name == "Methodology":
    from views import methodology
    methodology.render()
