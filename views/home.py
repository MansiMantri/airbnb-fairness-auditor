"""
pages/home.py
-------------
Landing / home page — editorial hero with key findings.
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np


def render(get_artifacts_fn):
    """Render the home page."""

    # ── Hero Banner ───────────────────────────────────────────────────────────
    st.markdown("""
    <div class="hero-banner">
        <div style="display:flex; justify-content:space-between; align-items:flex-start; flex-wrap:wrap; gap:2rem;">
            <div style="flex:1; min-width:300px;">
                <div style="margin-bottom:1rem;">
                    <span class="tag tag-red">RESPONSIBLE AI</span>
                    <span class="tag tag-amber">ALGORITHMIC BIAS</span>
                    <span class="tag tag-blue">NYC HOUSING</span>
                </div>
                <h1 class="hero-title">
                    When the Algorithm<br>
                    <span>Discriminates.</span>
                </h1>
                <p class="hero-subtitle">
                    We trained a pricing model on 12,000 Airbnb listings — then audited it 
                    for racial and geographic bias. What we found was systematic, measurable, 
                    and fixable.
                </p>
            </div>
            <div style="display:flex; gap:2.5rem; flex-wrap:wrap;">
                <div style="text-align:center;">
                    <div class="hero-stat">14%</div>
                    <div class="hero-stat-label">Pricing Gap</div>
                </div>
                <div style="text-align:center;">
                    <div class="hero-stat">12K</div>
                    <div class="hero-stat-label">Listings Audited</div>
                </div>
                <div style="text-align:center;">
                    <div class="hero-stat">22</div>
                    <div class="hero-stat-label">Features Controlled</div>
                </div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Load artifacts ────────────────────────────────────────────────────────
    with st.spinner("Loading model..."):
        artifacts = get_artifacts_fn()

    if artifacts is None:
        st.warning("Model not yet trained. Click **Audit Dashboard** to trigger training.")
        return

    fm     = artifacts["fairness_metrics"]
    em     = artifacts["eval_metrics"]
    gs     = fm["group_stats"]
    gap    = fm["price_gap_pct"]
    gap_ab = fm["price_gap_abs"]

    # ── Key Metrics Row ───────────────────────────────────────────────────────
    st.markdown("### Key Findings")
    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.metric("Model R² Score", f"{em['r2']:.3f}", help="How well the model explains price variance")
    with c2:
        st.metric("Mean Abs Error", f"${em['mae']:.2f}", help="Average prediction error in dollars")
    with c3:
        st.metric("Racial Price Gap", f"{gap:.1f}%", delta=f"-${gap_ab:.0f} avg", delta_color="inverse")
    with c4:
        majority_black_count = artifacts["test_df"][
            artifacts["test_df"]["neighbourhood_category"] == "Majority-Black"
        ].shape[0]
        st.metric("Affected Listings", f"{majority_black_count:,}", help="Listings in majority-Black areas in test set")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Two column layout: chart + findings ──────────────────────────────────
    col_left, col_right = st.columns([1.4, 1])

    with col_left:
        # ── Group price comparison chart ──────────────────────────────────
        st.markdown('<div class="section-header" style="font-size:1.4rem;">Predicted Price by Neighbourhood Type</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-sub">Controlling for 22 listing features</div>', unsafe_allow_html=True)

        color_map = {
            "Majority-Black": "#ff4757",
            "Mixed":          "#ffa502",
            "Majority-White": "#2ed573",
        }

        fig = go.Figure()
        for _, row in gs.iterrows():
            cat = row["neighbourhood_category"]
            fig.add_trace(go.Bar(
                x=[cat],
                y=[row["mean_predicted"]],
                name=cat,
                marker_color=color_map.get(cat, "#888"),
                text=[f"${row['mean_predicted']:.0f}"],
                textposition="outside",
                textfont=dict(family="JetBrains Mono", size=14, color="#f0f0f5"),
            ))
            # Actual price line
            fig.add_trace(go.Scatter(
                x=[cat],
                y=[row["mean_actual"]],
                mode="markers",
                name=f"{cat} (actual)",
                marker=dict(symbol="diamond", size=12, color="#ffffff",
                            line=dict(color=color_map.get(cat, "#888"), width=2)),
                showlegend=False,
            ))

        fig.update_layout(
            plot_bgcolor="#0d0d16",
            paper_bgcolor="#0d0d16",
            font=dict(family="DM Sans", color="#9090aa"),
            showlegend=False,
            margin=dict(t=20, b=20, l=10, r=10),
            yaxis=dict(
                gridcolor="rgba(255,255,255,0.05)",
                tickprefix="$",
                color="#7070aa",
            ),
            xaxis=dict(color="#7070aa"),
            height=320,
            bargap=0.35,
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_right:
        # ── Finding cards ─────────────────────────────────────────────────
        st.markdown('<div class="section-header" style="font-size:1.4rem;">What We Found</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-sub">After controlling for all listing features</div>', unsafe_allow_html=True)

        st.markdown(f"""
        <div class="card card-red">
            <div style="font-size:0.72rem; color:#ff4757; text-transform:uppercase; letter-spacing:0.08em; margin-bottom:0.5rem;">Finding #1 — Pricing Gap</div>
            <div style="color:#f0f0f5; font-size:0.95rem; line-height:1.6;">
                Equivalent listings in <strong style="color:#ff4757;">majority-Black neighbourhoods</strong> 
                are priced <strong style="color:#ff4757;">{gap:.1f}% lower</strong> (${gap_ab:.0f}/night) 
                than identical listings in white neighbourhoods.
            </div>
        </div>

        <div class="card card-amber">
            <div style="font-size:0.72rem; color:#ffa502; text-transform:uppercase; letter-spacing:0.08em; margin-bottom:0.5rem;">Finding #2 — Feature Leakage</div>
            <div style="color:#f0f0f5; font-size:0.95rem; line-height:1.6;">
                SHAP analysis reveals <strong style="color:#ffa502;">neighbourhood demographics</strong> 
                appear in the model's top 5 features — even when not explicitly included.
            </div>
        </div>

        <div class="card card-green">
            <div style="font-size:0.72rem; color:#2ed573; text-transform:uppercase; letter-spacing:0.08em; margin-bottom:0.5rem;">Finding #3 — Model Performance</div>
            <div style="color:#f0f0f5; font-size:0.95rem; line-height:1.6;">
                The model achieves <strong style="color:#2ed573;">R² = {em['r2']:.3f}</strong> — 
                strong predictive accuracy — which makes the bias more dangerous, not less.
            </div>
        </div>
        """, unsafe_allow_html=True)

    # ── Neighbourhood heatmap ─────────────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-header" style="font-size:1.4rem;">Neighbourhood-Level Price Gap</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Difference between predicted and fair price, by neighbourhood</div>', unsafe_allow_html=True)

    nbh_stats = fm["neighbourhood_stats"].copy()
    nbh_stats["gap_pct"] = ((nbh_stats["mean_actual"] - nbh_stats["mean_predicted"])
                             / nbh_stats["mean_actual"] * 100).round(1)

    # Sort by category then gap
    cat_order = {"Majority-Black": 0, "Mixed": 1, "Majority-White": 2}
    nbh_stats["_order"] = nbh_stats["neighbourhood_category"].map(cat_order)
    nbh_stats = nbh_stats.sort_values(["_order", "gap_pct"])

    color_seq = nbh_stats["neighbourhood_category"].map({
        "Majority-Black": "#ff4757",
        "Mixed":          "#ffa502",
        "Majority-White": "#2ed573",
    })

    fig2 = go.Figure(go.Bar(
        x=nbh_stats["neighbourhood"],
        y=nbh_stats["mean_predicted"],
        marker_color=color_seq,
        text=["$" + str(int(v)) for v in nbh_stats["mean_predicted"]],
        textposition="outside",
        textfont=dict(size=10, color="#9090aa"),
        hovertemplate=(
            "<b>%{x}</b><br>"
            "Predicted: $%{y:.0f}/night<br>"
            "<extra></extra>"
        ),
    ))
    fig2.update_layout(
        plot_bgcolor="#0d0d16",
        paper_bgcolor="#0d0d16",
        font=dict(family="DM Sans", color="#9090aa"),
        margin=dict(t=20, b=80, l=10, r=10),
        yaxis=dict(gridcolor="rgba(255,255,255,0.05)", tickprefix="$", color="#7070aa"),
        xaxis=dict(color="#7070aa", tickangle=-40),
        height=380,
    )
    st.plotly_chart(fig2, use_container_width=True)

    # ── Legend ────────────────────────────────────────────────────────────────
    st.markdown("""
    <div style="display:flex; gap:1.5rem; justify-content:center; margin-top:-0.5rem; margin-bottom:1rem;">
        <span><span style="display:inline-block;width:12px;height:12px;background:#ff4757;border-radius:2px;margin-right:6px;"></span><span style="color:#9090aa;font-size:0.8rem;">Majority-Black (&gt;50%)</span></span>
        <span><span style="display:inline-block;width:12px;height:12px;background:#ffa502;border-radius:2px;margin-right:6px;"></span><span style="color:#9090aa;font-size:0.8rem;">Mixed (20–50%)</span></span>
        <span><span style="display:inline-block;width:12px;height:12px;background:#2ed573;border-radius:2px;margin-right:6px;"></span><span style="color:#9090aa;font-size:0.8rem;">Majority-White (&lt;20%)</span></span>
    </div>
    """, unsafe_allow_html=True)

    # ── CTA ───────────────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("""
    <div style="text-align:center; padding:1.5rem 0;">
        <div style="color:#5050aa; font-size:0.8rem; letter-spacing:0.06em; text-transform:uppercase; margin-bottom:0.8rem;">
            Explore the full audit →
        </div>
        <div style="color:#7070aa; font-size:0.85rem;">
            Use the sidebar to dive into the <strong style="color:#f0f0f5;">Audit Dashboard</strong>, 
            <strong style="color:#f0f0f5;">SHAP Explorer</strong>, or test the 
            <strong style="color:#f0f0f5;">Price Predictor</strong>
        </div>
    </div>
    """, unsafe_allow_html=True)
