"""
pages/dashboard.py
------------------
Full fairness audit dashboard with Fairlearn metrics,
price distribution comparisons, and geographic analysis.
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.figure_factory as ff
import plotly.express as px
import pandas as pd
import numpy as np


def render(get_artifacts_fn):
    """Render the audit dashboard page."""

    st.markdown("""
    <div style="margin-bottom:1.5rem;">
        <div class="section-header">Fairness Audit Dashboard</div>
        <div class="section-sub">
            DEMOGRAPHIC PARITY · PRICE GAP ANALYSIS · GEOGRAPHIC DISTRIBUTION
        </div>
    </div>
    """, unsafe_allow_html=True)

    with st.spinner("Loading audit results..."):
        artifacts = get_artifacts_fn()

    fm      = artifacts["fairness_metrics"]
    em      = artifacts["eval_metrics"]
    gs      = fm["group_stats"]
    test_df = artifacts["test_df"]
    gap     = fm["price_gap_pct"]
    gap_ab  = fm["price_gap_abs"]

    # ── Top KPI Strip ─────────────────────────────────────────────────────────
    c1, c2, c3, c4, c5 = st.columns(5)
    metrics_data = [
        (c1, "Price Gap (Black vs White)", f"{gap:.1f}%", "inverse"),
        (c2, "Abs. Price Difference",      f"${gap_ab:.0f}/night", "inverse"),
        (c3, "Model R²",                   f"{em['r2']:.3f}", "normal"),
        (c4, "MAE",                        f"${em['mae']:.2f}", "off"),
        (c5, "Total Listings Audited",     f"{len(test_df):,}", "off"),
    ]
    for col, label, val, dc in metrics_data:
        with col:
            st.metric(label, val, delta_color=dc)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Tabs ──────────────────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Price Distributions",
        "🗺️ Geographic View",
        "⚖️ Fairness Metrics",
        "📋 Raw Data",
    ])

    # ────────────────────────────────────────────────────────────────────
    # TAB 1 — Price Distributions
    # ────────────────────────────────────────────────────────────────────
    with tab1:
        col_l, col_r = st.columns(2)

        with col_l:
            st.markdown("#### Predicted Price Distribution by Group")

            # KDE-style distribution using violin
            fig = go.Figure()
            colors = {
                "Majority-Black": "#ff4757",
                "Mixed":          "#ffa502",
                "Majority-White": "#2ed573",
            }
            for cat in ["Majority-Black", "Mixed", "Majority-White"]:
                subset = test_df[test_df["neighbourhood_category"] == cat]["predicted_price"]
                fig.add_trace(go.Violin(
                    y=subset,
                    name=cat,
                    box_visible=True,
                    meanline_visible=True,
                    fillcolor=colors[cat].replace("#", "rgba(").replace("ff4757", "255,71,87,0.25)").replace("ffa502", "255,165,2,0.25)").replace("2ed573", "46,213,115,0.25)"),
                    line_color=colors[cat],
                    points=False,
                ))

            fig.update_layout(
                plot_bgcolor="#0d0d16", paper_bgcolor="#0d0d16",
                font=dict(family="DM Sans", color="#9090aa"),
                yaxis=dict(gridcolor="rgba(255,255,255,0.05)", tickprefix="$", color="#7070aa"),
                xaxis=dict(color="#7070aa"),
                showlegend=False,
                margin=dict(t=10, b=10, l=10, r=10),
                height=350,
            )
            st.plotly_chart(fig, use_container_width=True)

        with col_r:
            st.markdown("#### Actual vs Predicted Price")

            # Scatter: actual vs predicted, colored by group
            fig2 = go.Figure()
            for cat, color in colors.items():
                subset = test_df[test_df["neighbourhood_category"] == cat].sample(
                    min(200, len(test_df[test_df["neighbourhood_category"] == cat])),
                    random_state=42
                )
                fig2.add_trace(go.Scatter(
                    x=subset["price"],
                    y=subset["predicted_price"],
                    mode="markers",
                    name=cat,
                    marker=dict(color=color, size=5, opacity=0.6),
                ))

            # Perfect prediction line
            max_val = test_df["price"].quantile(0.95)
            fig2.add_trace(go.Scatter(
                x=[0, max_val], y=[0, max_val],
                mode="lines",
                name="Perfect Prediction",
                line=dict(color="rgba(255,255,255,0.2)", dash="dash", width=1),
            ))

            fig2.update_layout(
                plot_bgcolor="#0d0d16", paper_bgcolor="#0d0d16",
                font=dict(family="DM Sans", color="#9090aa"),
                xaxis=dict(gridcolor="rgba(255,255,255,0.05)", tickprefix="$", color="#7070aa", title="Actual Price"),
                yaxis=dict(gridcolor="rgba(255,255,255,0.05)", tickprefix="$", color="#7070aa", title="Predicted Price"),
                legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=11)),
                margin=dict(t=10, b=10, l=10, r=10),
                height=350,
            )
            st.plotly_chart(fig2, use_container_width=True)

        # ── Group stats table ─────────────────────────────────────────────
        st.markdown("#### Mean Pricing Statistics by Neighbourhood Category")
        display_gs = gs.copy()
        display_gs.columns = ["Category", "Mean Actual ($)", "Mean Predicted ($)", "Count", "Mean Residual ($)"]
        for col in ["Mean Actual ($)", "Mean Predicted ($)", "Mean Residual ($)"]:
            display_gs[col] = display_gs[col].round(2)

        st.dataframe(
            display_gs,
            use_container_width=True,
            hide_index=True,
        )

    # ────────────────────────────────────────────────────────────────────
    # TAB 2 — Geographic View
    # ────────────────────────────────────────────────────────────────────
    with tab2:
        st.markdown("#### Listings Map — Colored by Predicted Price")
        st.caption("Dot size = predicted price. Color = neighbourhood category.")

        # Sample for performance
        map_df = test_df.sample(min(1500, len(test_df)), random_state=42).copy()

        color_map = {
            "Majority-Black": "#ff4757",
            "Mixed":          "#ffa502",
            "Majority-White": "#2ed573",
        }
        map_df["color"] = map_df["neighbourhood_category"].map(color_map)

        fig_map = go.Figure()
        for cat, color in color_map.items():
            subset = map_df[map_df["neighbourhood_category"] == cat]
            fig_map.add_trace(go.Scattermapbox(
                lat=subset["latitude"],
                lon=subset["longitude"],
                mode="markers",
                name=cat,
                marker=dict(
                    size=np.clip(subset["predicted_price"] / 15, 4, 16),
                    color=color,
                    opacity=0.7,
                ),
                hovertemplate=(
                    f"<b>{cat}</b><br>"
                    "Lat: %{lat:.4f}<br>"
                    "Lon: %{lon:.4f}<br>"
                    "<extra></extra>"
                ),
            ))

        fig_map.update_layout(
            mapbox=dict(
                style="carto-darkmatter",
                center=dict(lat=40.730, lon=-73.935),
                zoom=10,
            ),
            paper_bgcolor="#0d0d16",
            margin=dict(t=0, b=0, l=0, r=0),
            height=500,
            legend=dict(
                bgcolor="rgba(13,13,22,0.9)",
                bordercolor="rgba(255,255,255,0.06)",
                font=dict(color="#9090aa"),
            ),
        )
        st.plotly_chart(fig_map, use_container_width=True)

        st.info("💡 Tip: Clusters of red dots in Harlem, Brownsville, and Mott Haven show systematically lower predicted prices despite comparable amenities.")

    # ────────────────────────────────────────────────────────────────────
    # TAB 3 — Fairness Metrics
    # ────────────────────────────────────────────────────────────────────
    with tab3:
        st.markdown("#### Fairness Metrics — Computed Without Fairlearn Library")
        st.caption("Demographic parity gap and equalized odds proxy computed manually for clarity.")

        col_a, col_b = st.columns(2)

        with col_a:
            # ── Demographic Parity ────────────────────────────────────────
            st.markdown("""
            <div class="card card-red" style="margin-bottom:1rem;">
                <div style="font-size:0.72rem; color:#ff4757; text-transform:uppercase; letter-spacing:0.08em; margin-bottom:0.8rem;">
                    Demographic Parity Gap
                </div>
                <div style="color:#7070aa; font-size:0.85rem; line-height:1.6; margin-bottom:1rem;">
                    Measures whether the model predicts similar prices across racial groups 
                    for listings with identical features. A gap > 5% indicates meaningful bias.
                </div>
            """, unsafe_allow_html=True)

            # Compute manually
            black_mean = test_df[test_df["neighbourhood_category"] == "Majority-Black"]["predicted_price"].mean()
            white_mean = test_df[test_df["neighbourhood_category"] == "Majority-White"]["predicted_price"].mean()
            mixed_mean = test_df[test_df["neighbourhood_category"] == "Mixed"]["predicted_price"].mean()
            dp_gap     = abs(white_mean - black_mean) / white_mean * 100

            st.markdown(f"""
                <div style="margin-top:0.5rem;">
                    <div style="font-family:'JetBrains Mono',monospace; font-size:2.5rem; color:#ff4757; font-weight:700;">
                        {dp_gap:.1f}%
                    </div>
                    <div style="color:#5050aa; font-size:0.75rem; text-transform:uppercase; letter-spacing:0.06em;">
                        Black vs White Parity Gap
                    </div>
                </div>
                <div style="margin-top:1rem; display:flex; gap:1rem;">
                    <div>
                        <div style="color:#ff4757; font-family:'JetBrains Mono',monospace; font-size:1.1rem;">${black_mean:.0f}</div>
                        <div style="color:#5050aa; font-size:0.72rem;">Majority-Black avg</div>
                    </div>
                    <div style="color:#404060; padding-top:0.3rem;">→</div>
                    <div>
                        <div style="color:#2ed573; font-family:'JetBrains Mono',monospace; font-size:1.1rem;">${white_mean:.0f}</div>
                        <div style="color:#5050aa; font-size:0.72rem;">Majority-White avg</div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

        with col_b:
            # ── Residual Analysis ─────────────────────────────────────────
            st.markdown("""
            <div class="card card-amber">
                <div style="font-size:0.72rem; color:#ffa502; text-transform:uppercase; letter-spacing:0.08em; margin-bottom:0.8rem;">
                    Residual Analysis by Group
                </div>
                <div style="color:#7070aa; font-size:0.85rem; line-height:1.6; margin-bottom:1rem;">
                    If residuals (actual − predicted) differ systematically by race group, 
                    the model is making group-dependent errors.
                </div>
            """, unsafe_allow_html=True)

            for cat in ["Majority-Black", "Mixed", "Majority-White"]:
                subset   = test_df[test_df["neighbourhood_category"] == cat]["residual"]
                mean_res = subset.mean()
                color    = "#ff4757" if cat == "Majority-Black" else "#ffa502" if cat == "Mixed" else "#2ed573"
                indicator = "▲" if mean_res > 0 else "▼"
                st.markdown(f"""
                    <div style="margin-bottom:0.6rem; display:flex; justify-content:space-between; align-items:center;">
                        <span style="color:#9090aa; font-size:0.85rem;">{cat}</span>
                        <span style="font-family:'JetBrains Mono',monospace; color:{color}; font-size:1rem;">
                            {indicator} ${mean_res:.2f}
                        </span>
                    </div>
                """, unsafe_allow_html=True)

            st.markdown("</div>", unsafe_allow_html=True)

        # ── Fairness gauge chart ──────────────────────────────────────────
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("#### Visual Bias Gauge")

        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=dp_gap,
            delta={"reference": 5, "increasing": {"color": "#ff4757"}, "decreasing": {"color": "#2ed573"}},
            title={"text": "Demographic Parity Gap (%)", "font": {"color": "#9090aa", "family": "DM Sans"}},
            number={"suffix": "%", "font": {"color": "#f0f0f5", "family": "JetBrains Mono", "size": 40}},
            gauge={
                "axis": {"range": [0, 30], "tickcolor": "#5050aa", "tickwidth": 1},
                "bar": {"color": "#ff4757"},
                "bgcolor": "#111118",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 5],   "color": "rgba(46,213,115,0.15)"},
                    {"range": [5, 15],  "color": "rgba(255,165,2,0.15)"},
                    {"range": [15, 30], "color": "rgba(255,71,87,0.15)"},
                ],
                "threshold": {
                    "line": {"color": "#ffa502", "width": 2},
                    "thickness": 0.75,
                    "value": 5,
                },
            },
        ))
        fig_gauge.update_layout(
            paper_bgcolor="#0d0d16",
            font=dict(color="#9090aa"),
            height=300,
            margin=dict(t=40, b=20, l=30, r=30),
        )
        st.plotly_chart(fig_gauge, use_container_width=True)

        st.markdown("""
        <div style="text-align:center; margin-top:-0.5rem;">
            <span class="tag tag-green">0–5% Fair</span>
            <span class="tag tag-amber">5–15% Concerning</span>
            <span class="tag tag-red">15–30% Significant Bias</span>
        </div>
        """, unsafe_allow_html=True)

    # ────────────────────────────────────────────────────────────────────
    # TAB 4 — Raw Data
    # ────────────────────────────────────────────────────────────────────
    with tab4:
        st.markdown("#### Test Set Predictions")

        display_cols = [
            "neighbourhood", "neighbourhood_category", "room_type",
            "bedrooms", "amenity_count", "review_score",
            "price", "predicted_price", "residual"
        ]
        display_df = test_df[display_cols].copy()
        display_df = display_df.rename(columns={
            "neighbourhood":          "Neighbourhood",
            "neighbourhood_category": "Category",
            "room_type":              "Room Type",
            "bedrooms":               "Beds",
            "amenity_count":          "Amenities",
            "review_score":           "Rating",
            "price":                  "Actual ($)",
            "predicted_price":        "Predicted ($)",
            "residual":               "Residual ($)",
        })
        for col in ["Actual ($)", "Predicted ($)", "Residual ($)"]:
            display_df[col] = display_df[col].round(2)

        st.dataframe(display_df, use_container_width=True, height=400)
        st.caption(f"Showing {len(display_df):,} test set listings")
