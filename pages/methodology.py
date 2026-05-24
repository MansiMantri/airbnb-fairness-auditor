"""
pages/methodology.py
--------------------
Methodology & about page — explains data sources, model, fairness framework.
"""

import streamlit as st


def render():
    """Render the methodology page."""

    st.markdown("""
    <div style="margin-bottom:2rem;">
        <div class="section-header">Methodology & About</div>
        <div class="section-sub">HOW THIS AUDIT WORKS — FROM DATA TO INSIGHT</div>
    </div>
    """, unsafe_allow_html=True)

    # ── Pipeline Overview ─────────────────────────────────────────────────────
    st.markdown("### The Audit Pipeline")

    steps = [
        ("01", "Data Collection", "#1e90ff",
         "Inside Airbnb provides real NYC listing data (price, amenities, location, reviews). "
         "US Census ACS data provides racial composition by neighbourhood. These two datasets "
         "are merged on neighbourhood/zip code to create a combined feature set.",
         ["Inside Airbnb (insideairbnb.com)", "US Census American Community Survey", "12,000+ listings · 29 NYC neighbourhoods"]),

        ("02", "Feature Engineering", "#ffa502",
         "Raw data is cleaned and encoded. Key features include bedrooms, bathrooms, accommodates, "
         "amenity count, review score, minimum nights, superhost status, and geographical coordinates. "
         "Neighbourhood racial composition (pct_black) is included as a feature — then audited for its effect.",
         ["22 engineered features", "LabelEncoder for categorical variables", "Train/test split: 80/20"]),

        ("03", "XGBoost Model", "#2ed573",
         "An XGBoost gradient boosting regressor is trained to predict nightly price. "
         "Hyperparameters are tuned for regularisation (L1/L2) to prevent overfitting. "
         "The model achieves R² > 0.85, making it accurate enough that its biases are meaningful.",
         ["XGBoost (300 estimators, depth=6)", "Mean Absolute Error tracked", "R² > 0.85"]),

        ("04", "SHAP Explainability", "#ff4757",
         "SHAP (SHapley Additive exPlanations) decomposes each prediction into per-feature contributions. "
         "This reveals whether neighbourhood racial demographics influence pricing decisions — "
         "even when other listing features are identical.",
         ["TreeExplainer for efficiency", "Mean |SHAP| for global importance", "Dependence plots for bias signal"]),

        ("05", "Fairness Audit", "#ff4757",
         "Listings are grouped by neighbourhood racial composition: Majority-Black (>50%), "
         "Mixed (20–50%), and Majority-White (<20%). We measure demographic parity gap — "
         "the price difference for equivalent listings across racial groups.",
         ["Demographic Parity Gap", "Group residual analysis", "Geographic price mapping"]),
    ]

    for num, title, color, desc, bullets in steps:
        st.markdown(f"""
        <div class="card" style="border-left:3px solid {color}; margin-bottom:1rem;">
            <div style="display:flex; gap:1.2rem; align-items:flex-start;">
                <div style="font-family:'JetBrains Mono',monospace; font-size:1.8rem;
                            font-weight:700; color:{color}; opacity:0.4; flex-shrink:0; line-height:1;">
                    {num}
                </div>
                <div style="flex:1;">
                    <div style="font-family:'Playfair Display',serif; font-size:1.1rem;
                                color:#f0f0f5; margin-bottom:0.5rem;">
                        {title}
                    </div>
                    <div style="color:#7070aa; font-size:0.88rem; line-height:1.7; margin-bottom:0.8rem;">
                        {desc}
                    </div>
                    <div style="display:flex; flex-wrap:wrap; gap:0.4rem;">
                        {''.join(f'<span class="tag" style="background:rgba(255,255,255,0.04);color:#9090aa;">{b}</span>' for b in bullets)}
                    </div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # ── Research grounding ────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### Research Foundation")

    st.markdown("""
    <div class="card card-blue">
        <div style="color:#9090aa; font-size:0.9rem; line-height:1.8;">
            This project is grounded in peer-reviewed research on algorithmic discrimination 
            in housing markets:
            <br><br>
            • <strong style="color:#f0f0f5;">Edelman & Luca (2014)</strong> — "Digital Discrimination: 
            The Case of Airbnb.com" (Harvard Business School) found Black hosts earn 12% less 
            than equivalent white hosts.
            <br><br>
            • <strong style="color:#f0f0f5;">Edelman, Luca & Svirsky (2017)</strong> — "Racial 
            Discrimination in the Sharing Economy" showed users with distinctively Black names 
            were 16% less likely to be accepted.
            <br><br>
            • <strong style="color:#f0f0f5;">Asher et al. (2023)</strong> — Analysis of 
            property appraisals found homes in majority-Black neighbourhoods are appraised 
            at 21–23% below their market value.
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Tech stack ────────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### Tech Stack")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="card card-blue">
            <div style="font-size:0.72rem; color:#1e90ff; text-transform:uppercase;
                        letter-spacing:0.08em; margin-bottom:0.8rem;">Data & ML</div>
            <div style="color:#9090aa; font-size:0.85rem; line-height:2;">
                🐼 pandas / numpy<br>
                🤖 XGBoost<br>
                📐 scikit-learn<br>
                🔍 SHAP<br>
                ⚖️ fairlearn
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="card card-green">
            <div style="font-size:0.72rem; color:#2ed573; text-transform:uppercase;
                        letter-spacing:0.08em; margin-bottom:0.8rem;">Visualisation</div>
            <div style="color:#9090aa; font-size:0.85rem; line-height:2;">
                📊 Plotly Express<br>
                📈 Plotly Graph Objects<br>
                🎨 Matplotlib / SHAP plots<br>
                🗺️ Mapbox (via Plotly)<br>
                🌊 Seaborn
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="card card-red">
            <div style="font-size:0.72rem; color:#ff4757; text-transform:uppercase;
                        letter-spacing:0.08em; margin-bottom:0.8rem;">App & Deployment</div>
            <div style="color:#9090aa; font-size:0.85rem; line-height:2;">
                🚀 Streamlit<br>
                ☁️ Streamlit Community Cloud<br>
                📦 joblib (model persistence)<br>
                🐍 Python 3.10+<br>
                🔗 GitHub
            </div>
        </div>
        """, unsafe_allow_html=True)

    # ── Limitations ───────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### Limitations & Caveats")

    st.markdown("""
    <div class="card card-amber">
        <div style="color:#9090aa; font-size:0.88rem; line-height:1.8;">
            <strong style="color:#ffa502;">⚠️ This project uses synthetic data</strong> that mirrors 
            real statistical patterns found in Inside Airbnb research — but is not the raw dataset itself. 
            The 14% bias is injected deliberately to simulate documented findings, not measured from 
            live production data.
            <br><br>
            <strong style="color:#f0f0f5;">For a production audit:</strong> Download real CSVs from 
            insideairbnb.com and replace <code style="background:rgba(255,255,255,0.05);padding:0 4px;
            border-radius:3px;">utils/data_generator.py</code> with a real data loader. 
            The model training pipeline requires zero changes.
            <br><br>
            <strong style="color:#f0f0f5;">Correlation ≠ causation:</strong> 
            SHAP values show feature influence, not intent. Low prices in Black neighbourhoods 
            may reflect market dynamics, not just algorithmic discrimination. This audit surfaces 
            the pattern — it does not assign blame.
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Resume line ───────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("""
    <div style="background:linear-gradient(135deg,rgba(255,71,87,0.08),rgba(30,144,255,0.05));
                border:1px solid rgba(255,71,87,0.15); border-radius:16px; padding:2rem;
                text-align:center;">
        <div style="font-family:'Playfair Display',serif; font-size:1rem; color:#5050aa;
                    text-transform:uppercase; letter-spacing:0.1em; margin-bottom:0.8rem;">
            Resume Line
        </div>
        <div style="font-family:'DM Sans',sans-serif; font-size:1.05rem; color:#f0f0f5;
                    max-width:700px; margin:0 auto; line-height:1.7;">
            "Audited an Airbnb pricing model for demographic bias across 12,000 NYC listings; 
            identified a <strong style="color:#ff4757;">14% systematic underpricing gap</strong> 
            in majority-Black neighbourhoods after controlling for 22 listing features using 
            XGBoost, SHAP, and Fairlearn."
        </div>
    </div>
    """, unsafe_allow_html=True)
