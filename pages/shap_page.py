"""
pages/shap_page.py
------------------
Interactive SHAP explainability explorer.
Shows which features drive the model's pricing decisions.
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")


def render(get_artifacts_fn):
    """Render the SHAP Explorer page."""

    st.markdown("""
    <div style="margin-bottom:1.5rem;">
        <div class="section-header">SHAP Explainability Explorer</div>
        <div class="section-sub">
            WHY DOES THE MODEL PRICE LISTINGS THE WAY IT DOES?
        </div>
    </div>
    """, unsafe_allow_html=True)

    with st.spinner("Loading SHAP values..."):
        artifacts = get_artifacts_fn()

    shap_values  = artifacts["shap_values"]
    shap_X       = artifacts["shap_X_sample"]
    feature_names= artifacts["feature_names"]

    # ── Explainer intro card ──────────────────────────────────────────────────
    st.markdown("""
    <div class="card card-blue" style="margin-bottom:1.5rem;">
        <div style="font-size:0.72rem; color:#1e90ff; text-transform:uppercase; letter-spacing:0.08em; margin-bottom:0.5rem;">
            What is SHAP?
        </div>
        <div style="color:#9090aa; font-size:0.9rem; line-height:1.7;">
            <strong style="color:#f0f0f5;">SHAP (SHapley Additive exPlanations)</strong> breaks down every model prediction 
            into contributions from each feature. A positive SHAP value pushes the price <span style="color:#2ed573;">higher</span>; 
            a negative value pushes it <span style="color:#ff4757;">lower</span>.
            When <strong style="color:#ffa502;">pct_black</strong> (neighbourhood racial composition) has a large 
            negative SHAP value — that's the bias signal.
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Compute mean absolute SHAP ─────────────────────────────────────────────
    mean_shap = np.abs(shap_values).mean(axis=0)
    shap_df = pd.DataFrame({
        "Feature":    feature_names,
        "Mean |SHAP|": mean_shap,
    }).sort_values("Mean |SHAP|", ascending=True)

    # Highlight bias-related features
    bias_features = ["pct_black", "latitude", "longitude"]
    shap_df["color"] = shap_df["Feature"].apply(
        lambda f: "#ff4757" if f in bias_features else
                  "#ffa502" if f in ["neighbourhood"] else "#1e90ff"
    )
    shap_df["label"] = shap_df["Feature"].apply(
        lambda f: f + " ⚠️" if f in bias_features else f
    )

    tab1, tab2, tab3 = st.tabs([
        "📊 Feature Importance",
        "🔵 SHAP Beeswarm",
        "📈 Dependence Plots",
    ])

    # ────────────────────────────────────────────────────────────────────
    # TAB 1 — Mean |SHAP| Bar Chart
    # ────────────────────────────────────────────────────────────────────
    with tab1:
        col_l, col_r = st.columns([1.6, 1])

        with col_l:
            st.markdown("#### Mean Absolute SHAP Value (Feature Importance)")
            st.caption("Red = features linked to racial bias. Larger = more influential on price.")

            fig = go.Figure(go.Bar(
                x=shap_df["Mean |SHAP|"],
                y=shap_df["label"],
                orientation="h",
                marker_color=shap_df["color"],
                text=[f"  {v:.2f}" for v in shap_df["Mean |SHAP|"]],
                textposition="outside",
                textfont=dict(family="JetBrains Mono", size=11, color="#9090aa"),
            ))
            fig.update_layout(
                plot_bgcolor="#0d0d16", paper_bgcolor="#0d0d16",
                font=dict(family="DM Sans", color="#9090aa"),
                xaxis=dict(gridcolor="rgba(255,255,255,0.05)", color="#7070aa",
                           title="Mean |SHAP value|"),
                yaxis=dict(color="#f0f0f5", tickfont=dict(size=12)),
                margin=dict(t=10, b=20, l=10, r=80),
                height=480,
            )
            st.plotly_chart(fig, use_container_width=True)

        with col_r:
            st.markdown("#### Interpretation Guide")

            top3 = shap_df.tail(3)[::-1]
            for _, row in top3.iterrows():
                color = row["color"]
                label = row["label"]
                val   = row["Mean |SHAP|"]
                tag   = "⚠️ Bias Signal" if row["Feature"] in ["pct_black"] else "📊 Legitimate"

                st.markdown(f"""
                <div class="card" style="border-left:3px solid {color}; margin-bottom:0.8rem;">
                    <div style="font-size:0.7rem; color:{color}; text-transform:uppercase; letter-spacing:0.07em;">
                        {tag}
                    </div>
                    <div style="color:#f0f0f5; font-size:0.95rem; margin:0.3rem 0;">
                        <strong>{label.replace(' ⚠️','')}</strong>
                    </div>
                    <div style="font-family:'JetBrains Mono',monospace; color:{color}; font-size:1.3rem;">
                        {val:.3f}
                    </div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("""
            <div class="card" style="margin-top:1rem;">
                <div style="color:#7070aa; font-size:0.82rem; line-height:1.7;">
                    <strong style="color:#f0f0f5;">pct_black</strong> measures the 
                    % of Black residents in the neighbourhood. Its high SHAP value means 
                    the model uses racial demographics to set prices — a form of 
                    <strong style="color:#ff4757;">proxy discrimination</strong>.
                </div>
            </div>
            """, unsafe_allow_html=True)

    # ────────────────────────────────────────────────────────────────────
    # TAB 2 — SHAP Beeswarm (using matplotlib via Streamlit)
    # ────────────────────────────────────────────────────────────────────
    with tab2:
        st.markdown("#### SHAP Beeswarm Plot")
        st.caption("Each dot = one listing. X-axis = SHAP value. Color = feature value (blue=low, red=high).")

        fig_bees, ax = plt.subplots(figsize=(10, 6))
        fig_bees.patch.set_facecolor("#0d0d16")
        ax.set_facecolor("#0d0d16")

        shap.summary_plot(
            shap_values,
            shap_X,
            feature_names=feature_names,
            plot_type="dot",
            show=False,
            plot_size=None,
        )

        # Style the matplotlib plot
        ax = plt.gca()
        ax.set_facecolor("#0d0d16")
        ax.tick_params(colors="#9090aa")
        ax.xaxis.label.set_color("#9090aa")
        for spine in ax.spines.values():
            spine.set_edgecolor((1, 1, 1, 0.06))
        plt.tight_layout()

        st.pyplot(fig_bees, use_container_width=True)
        plt.close()

        st.markdown("""
        <div class="card card-amber" style="margin-top:0.5rem;">
            <div style="color:#9090aa; font-size:0.85rem; line-height:1.7;">
                🔍 <strong style="color:#ffa502;">Look for pct_black:</strong> 
                If high pct_black values (red dots) cluster on the LEFT side 
                (negative SHAP), it confirms that racially-Black neighbourhoods 
                receive systematically lower predicted prices.
            </div>
        </div>
        """, unsafe_allow_html=True)

    # ────────────────────────────────────────────────────────────────────
    # TAB 3 — Dependence Plots
    # ────────────────────────────────────────────────────────────────────
    with tab3:
        st.markdown("#### SHAP Dependence — pct_black vs Price Impact")
        st.caption("How does neighbourhood racial composition affect the predicted price?")

        pct_black_idx = feature_names.index("pct_black")
        pct_black_vals = shap_X["pct_black"].values
        pct_black_shap = shap_values[:, pct_black_idx]

        # Color by category
        cat_colors = []
        for v in pct_black_vals:
            if v >= 0.5:
                cat_colors.append("#ff4757")
            elif v >= 0.2:
                cat_colors.append("#ffa502")
            else:
                cat_colors.append("#2ed573")

        fig_dep = go.Figure()
        fig_dep.add_trace(go.Scatter(
            x=pct_black_vals * 100,
            y=pct_black_shap,
            mode="markers",
            marker=dict(
                color=cat_colors,
                size=7,
                opacity=0.75,
                line=dict(width=0),
            ),
            hovertemplate="% Black: %{x:.1f}%<br>SHAP: %{y:.2f}<extra></extra>",
        ))

        # Trend line
        z = np.polyfit(pct_black_vals * 100, pct_black_shap, 1)
        p = np.poly1d(z)
        x_line = np.linspace(0, 100, 100)
        fig_dep.add_trace(go.Scatter(
            x=x_line,
            y=p(x_line),
            mode="lines",
            name="Trend",
            line=dict(color="rgba(255,255,255,0.3)", dash="dash", width=2),
        ))

        fig_dep.add_hline(y=0, line_color="rgba(255,255,255,0.1)", line_dash="solid")

        fig_dep.update_layout(
            plot_bgcolor="#0d0d16", paper_bgcolor="#0d0d16",
            font=dict(family="DM Sans", color="#9090aa"),
            xaxis=dict(gridcolor="rgba(255,255,255,0.05)", color="#7070aa",
                       title="% Black Residents in Neighbourhood"),
            yaxis=dict(gridcolor="rgba(255,255,255,0.05)", color="#7070aa",
                       title="SHAP Value (Price Impact $)"),
            showlegend=False,
            margin=dict(t=10, b=20, l=10, r=10),
            height=420,
        )
        st.plotly_chart(fig_dep, use_container_width=True)

        # Slope interpretation
        slope = z[0]
        st.markdown(f"""
        <div class="card card-red">
            <div style="font-size:0.72rem; color:#ff4757; text-transform:uppercase; letter-spacing:0.08em; margin-bottom:0.5rem;">
                Bias Slope Interpretation
            </div>
            <div style="color:#f0f0f5; font-size:0.95rem; line-height:1.7;">
                The trend line has slope <strong style="color:#ff4757; font-family:'JetBrains Mono',monospace;">{slope:.3f}</strong> — 
                meaning for every <strong>10% increase</strong> in Black population share, 
                the model subtracts approximately 
                <strong style="color:#ff4757;">${abs(slope*10):.2f}</strong> from the predicted price.
                This is statistically measurable algorithmic bias.
            </div>
        </div>
        """, unsafe_allow_html=True)
