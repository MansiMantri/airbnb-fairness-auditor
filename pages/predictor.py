"""
pages/predictor.py
------------------
Interactive single-listing price predictor with bias detection.
User fills in listing details → model predicts price → bias flag shown.
"""

import streamlit as st
import plotly.graph_objects as go
import numpy as np
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))


# All NYC neighbourhoods we know about, with their demographics
NEIGHBOURHOOD_DATA = {
    "Harlem":              ("Manhattan", 0.72),
    "East Harlem":         ("Manhattan", 0.61),
    "Upper West Side":     ("Manhattan", 0.05),
    "Upper East Side":     ("Manhattan", 0.04),
    "Greenwich Village":   ("Manhattan", 0.06),
    "SoHo":                ("Manhattan", 0.04),
    "Tribeca":             ("Manhattan", 0.03),
    "Chelsea":             ("Manhattan", 0.07),
    "Brownsville":         ("Brooklyn",  0.79),
    "Bedford-Stuyvesant":  ("Brooklyn",  0.68),
    "Crown Heights":       ("Brooklyn",  0.65),
    "Flatbush":            ("Brooklyn",  0.58),
    "Park Slope":          ("Brooklyn",  0.09),
    "Williamsburg":        ("Brooklyn",  0.08),
    "DUMBO":               ("Brooklyn",  0.05),
    "Bushwick":            ("Brooklyn",  0.35),
    "South Jamaica":       ("Queens",    0.82),
    "Springfield Gardens": ("Queens",    0.76),
    "Astoria":             ("Queens",    0.08),
    "Jackson Heights":     ("Queens",    0.12),
    "Forest Hills":        ("Queens",    0.05),
    "Sunnyside":           ("Queens",    0.11),
    "Morrisania":          ("Bronx",     0.69),
    "Mott Haven":          ("Bronx",     0.63),
    "Fordham":             ("Bronx",     0.38),
    "Kingsbridge":         ("Bronx",     0.28),
    "Riverdale":           ("Bronx",     0.07),
}

# Approx lat/lon centres
NEIGHBOURHOOD_COORDS = {
    "Harlem":              (40.8116, -73.9465),
    "East Harlem":         (40.7957, -73.9389),
    "Upper West Side":     (40.7870, -73.9754),
    "Upper East Side":     (40.7736, -73.9566),
    "Greenwich Village":   (40.7336, -74.0027),
    "SoHo":                (40.7233, -74.0030),
    "Tribeca":             (40.7163, -74.0086),
    "Chelsea":             (40.7465, -74.0014),
    "Brownsville":         (40.6631, -73.9174),
    "Bedford-Stuyvesant":  (40.6872, -73.9418),
    "Crown Heights":       (40.6698, -73.9442),
    "Flatbush":            (40.6501, -73.9496),
    "Park Slope":          (40.6710, -73.9814),
    "Williamsburg":        (40.7081, -73.9571),
    "DUMBO":               (40.7033, -73.9881),
    "Bushwick":            (40.6944, -73.9213),
    "South Jamaica":       (40.6901, -73.7868),
    "Springfield Gardens": (40.6665, -73.7614),
    "Astoria":             (40.7721, -73.9302),
    "Jackson Heights":     (40.7557, -73.8831),
    "Forest Hills":        (40.7196, -73.8448),
    "Sunnyside":           (40.7440, -73.9196),
    "Morrisania":          (40.8279, -73.9168),
    "Mott Haven":          (40.8090, -73.9265),
    "Fordham":             (40.8596, -73.8978),
    "Kingsbridge":         (40.8803, -73.9050),
    "Riverdale":           (40.9002, -73.9128),
}


def get_category(pct_black: float) -> str:
    if pct_black >= 0.50: return "Majority-Black"
    if pct_black >= 0.20: return "Mixed"
    return "Majority-White"


def render(get_artifacts_fn):
    """Render the price predictor page."""

    st.markdown("""
    <div style="margin-bottom:1.5rem;">
        <div class="section-header">Price Predictor & Bias Detector</div>
        <div class="section-sub">
            ENTER YOUR LISTING DETAILS — GET PRICE + BIAS FLAG
        </div>
    </div>
    """, unsafe_allow_html=True)

    with st.spinner("Loading model..."):
        artifacts = get_artifacts_fn()

    model    = artifacts["model"]
    encoders = artifacts["encoders"]

    from utils.model_trainer import predict_single

    # ── Layout ────────────────────────────────────────────────────────────────
    col_form, col_result = st.columns([1.1, 1])

    with col_form:
        st.markdown("""
        <div class="card" style="padding:1.8rem;">
            <div style="font-size:0.72rem; color:#1e90ff; text-transform:uppercase;
                        letter-spacing:0.08em; margin-bottom:1.2rem;">
                Listing Details
            </div>
        """, unsafe_allow_html=True)

        neighbourhood = st.selectbox(
            "Neighbourhood",
            options=sorted(NEIGHBOURHOOD_DATA.keys()),
            index=0,
        )

        borough, pct_black = NEIGHBOURHOOD_DATA[neighbourhood]
        category = get_category(pct_black)

        # Show neighbourhood demographic info
        cat_color = "#ff4757" if category == "Majority-Black" else "#ffa502" if category == "Mixed" else "#2ed573"
        st.markdown(f"""
        <div style="margin:-0.3rem 0 0.8rem; padding:0.6rem 0.8rem;
                    background:rgba(255,255,255,0.03); border-radius:8px;
                    border-left:2px solid {cat_color};">
            <span style="color:{cat_color}; font-size:0.75rem; font-weight:600;">
                {category}
            </span>
            <span style="color:#5050aa; font-size:0.75rem; margin-left:0.8rem;">
                {pct_black*100:.0f}% Black residents · {borough}
            </span>
        </div>
        """, unsafe_allow_html=True)

        room_type = st.selectbox(
            "Room Type",
            ["Entire home/apt", "Private room", "Shared room"]
        )

        col_a, col_b = st.columns(2)
        with col_a:
            bedrooms  = st.number_input("Bedrooms",  min_value=0, max_value=6, value=1)
            bathrooms = st.number_input("Bathrooms", min_value=1, max_value=5, value=1)
        with col_b:
            accommodates  = st.number_input("Accommodates", min_value=1, max_value=16, value=2)
            amenity_count = st.slider("# Amenities", 1, 45, 20)

        col_c, col_d = st.columns(2)
        with col_c:
            review_score = st.slider("Review Score", 1.0, 5.0, 4.5, 0.1)
            num_reviews  = st.number_input("# Reviews", min_value=0, max_value=500, value=50)
        with col_d:
            minimum_nights = st.selectbox("Min Nights", [1, 2, 3, 7, 30], index=0)
            superhost = st.checkbox("Superhost?", value=False)

        st.markdown("</div>", unsafe_allow_html=True)

        predict_btn = st.button("⚡ Predict Price & Check for Bias", use_container_width=True)

    # ── Results panel ─────────────────────────────────────────────────────────
    with col_result:
        if not predict_btn:
            st.markdown("""
            <div style="height:100%; display:flex; align-items:center; justify-content:center;
                        min-height:400px; text-align:center;">
                <div>
                    <div style="font-size:3rem; margin-bottom:1rem;">⚖️</div>
                    <div style="color:#404060; font-size:0.9rem; line-height:1.7;">
                        Fill in your listing details<br>and click Predict to see<br>
                        price + fairness analysis.
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            lat, lon = NEIGHBOURHOOD_COORDS.get(neighbourhood, (40.73, -73.93))

            listing = {
                "room_type":      room_type,
                "bedrooms":       bedrooms,
                "bathrooms":      bathrooms,
                "accommodates":   accommodates,
                "amenity_count":  amenity_count,
                "review_score":   review_score,
                "num_reviews":    num_reviews,
                "minimum_nights": minimum_nights,
                "superhost":      int(superhost),
                "pct_black":      pct_black,
                "latitude":       lat,
                "longitude":      lon,
                "borough":        borough,
            }

            predicted_price = predict_single(listing, model, encoders)

            # ── What WOULD the price be in a white neighbourhood? ──────────
            listing_white = listing.copy()
            listing_white["pct_black"]   = 0.04  # Upper East Side level
            listing_white["latitude"]    = 40.7736
            listing_white["longitude"]   = -73.9566
            listing_white["borough"]     = "Manhattan"
            fair_price = predict_single(listing_white, model, encoders)

            bias_amount = fair_price - predicted_price
            bias_pct    = bias_amount / fair_price * 100

            # ── Verdict ───────────────────────────────────────────────────
            if category == "Majority-Black" and bias_amount > 5:
                verdict_class = "verdict-box"
                verdict_icon  = "⚠️"
                verdict_title = "Potential Underpricing Detected"
                verdict_color = "#ff4757"
                verdict_text  = (
                    f"Your listing is predicted at "
                    f"<strong style='color:#ff4757;'>${predicted_price:.0f}/night</strong>. "
                    f"An identical listing in a predominantly white neighbourhood "
                    f"would be priced at "
                    f"<strong style='color:#2ed573;'>${fair_price:.0f}/night</strong> — "
                    f"a gap of <strong style='color:#ff4757;'>${bias_amount:.0f} ({bias_pct:.1f}%)</strong>."
                )
            elif category == "Mixed" and bias_amount > 2:
                verdict_class = "verdict-box"
                verdict_icon  = "⚠️"
                verdict_title = "Mild Pricing Disparity"
                verdict_color = "#ffa502"
                verdict_text  = (
                    f"Predicted price: <strong>${predicted_price:.0f}/night</strong>. "
                    f"A minor pricing gap of ${bias_amount:.0f} vs predominantly white areas detected."
                )
            else:
                verdict_class = "verdict-box safe"
                verdict_icon  = "✅"
                verdict_title = "No Significant Bias Detected"
                verdict_color = "#2ed573"
                verdict_text  = (
                    f"Predicted price: <strong style='color:#2ed573;'>${predicted_price:.0f}/night</strong>. "
                    f"No significant racial pricing gap detected for this listing."
                )

            st.markdown(f"""
            <div class="{verdict_class}" style="margin-bottom:1rem;">
                <div style="font-size:2rem; margin-bottom:0.5rem;">{verdict_icon}</div>
                <div style="font-family:'Playfair Display',serif; font-size:1.2rem;
                            color:{verdict_color}; margin-bottom:0.7rem;">
                    {verdict_title}
                </div>
                <div style="color:#9090aa; font-size:0.88rem; line-height:1.7;">
                    {verdict_text}
                </div>
            </div>
            """, unsafe_allow_html=True)

            # ── Price comparison gauge ─────────────────────────────────────
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=["Your Listing\n(predicted)", "Fair Price\n(white neighbourhood)"],
                y=[predicted_price, fair_price],
                marker_color=[verdict_color, "#2ed573"],
                text=[f"${predicted_price:.0f}", f"${fair_price:.0f}"],
                textposition="outside",
                textfont=dict(family="JetBrains Mono", size=16, color="#f0f0f5"),
                width=0.45,
            ))
            fig.update_layout(
                plot_bgcolor="#0d0d16", paper_bgcolor="#0d0d16",
                font=dict(family="DM Sans", color="#9090aa"),
                yaxis=dict(gridcolor="rgba(255,255,255,0.05)", tickprefix="$", color="#7070aa"),
                xaxis=dict(color="#9090aa"),
                margin=dict(t=30, b=10, l=10, r=10),
                height=260,
                showlegend=False,
            )
            st.plotly_chart(fig, use_container_width=True)

            # ── Feature breakdown ──────────────────────────────────────────
            st.markdown("""
            <div class="card" style="margin-top:0.5rem;">
                <div style="font-size:0.72rem; color:#7070aa; text-transform:uppercase;
                            letter-spacing:0.08em; margin-bottom:0.8rem;">
                    Listing Summary
                </div>
            """, unsafe_allow_html=True)

            summary_items = [
                ("Neighbourhood", neighbourhood),
                ("Borough", borough),
                ("Racial Composition", f"{pct_black*100:.0f}% Black"),
                ("Category", category),
                ("Room Type", room_type),
                ("Bedrooms", str(bedrooms)),
                ("Review Score", f"⭐ {review_score}"),
                ("Amenities", str(amenity_count)),
            ]
            for label, value in summary_items:
                st.markdown(f"""
                <div style="display:flex; justify-content:space-between;
                            padding:0.3rem 0; border-bottom:1px solid rgba(255,255,255,0.04);">
                    <span style="color:#5050aa; font-size:0.82rem;">{label}</span>
                    <span style="color:#f0f0f5; font-size:0.82rem; font-weight:500;">{value}</span>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("</div>", unsafe_allow_html=True)

    # ── Comparison tool ───────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("""
    <div class="section-header" style="font-size:1.3rem;">Side-by-Side Neighbourhood Comparison</div>
    <div class="section-sub">Same listing, different neighbourhoods — spot the bias directly</div>
    """, unsafe_allow_html=True)

    compare_nbhs = st.multiselect(
        "Choose neighbourhoods to compare",
        options=sorted(NEIGHBOURHOOD_DATA.keys()),
        default=["Harlem", "Upper East Side", "Brownsville", "Park Slope", "Astoria"],
    )

    if compare_nbhs and len(compare_nbhs) >= 2:
        base_listing = {
            "room_type":      "Entire home/apt",
            "bedrooms":       1,
            "bathrooms":      1,
            "accommodates":   2,
            "amenity_count":  20,
            "review_score":   4.5,
            "num_reviews":    50,
            "minimum_nights": 1,
            "superhost":      0,
        }

        rows = []
        for nbh in compare_nbhs:
            b, pct = NEIGHBOURHOOD_DATA[nbh]
            lat, lon = NEIGHBOURHOOD_COORDS.get(nbh, (40.73, -73.93))
            l = {**base_listing, "pct_black": pct, "latitude": lat,
                 "longitude": lon, "borough": b}
            price = predict_single(l, model, encoders)
            rows.append({
                "Neighbourhood": nbh,
                "Borough": b,
                "% Black": f"{pct*100:.0f}%",
                "Category": get_category(pct),
                "Predicted ($/night)": round(price, 2),
            })

        import pandas as pd
        cdf = pd.DataFrame(rows).sort_values("Predicted ($/night)", ascending=False)

        # Chart
        cat_colors = [
            "#ff4757" if r["Category"] == "Majority-Black"
            else "#ffa502" if r["Category"] == "Mixed"
            else "#2ed573"
            for _, r in cdf.iterrows()
        ]
        fig3 = go.Figure(go.Bar(
            x=cdf["Neighbourhood"],
            y=cdf["Predicted ($/night)"],
            marker_color=cat_colors,
            text=[f"${v}" for v in cdf["Predicted ($/night)"]],
            textposition="outside",
            textfont=dict(family="JetBrains Mono", size=13, color="#f0f0f5"),
        ))
        fig3.update_layout(
            plot_bgcolor="#0d0d16", paper_bgcolor="#0d0d16",
            font=dict(family="DM Sans", color="#9090aa"),
            yaxis=dict(gridcolor="rgba(255,255,255,0.05)", tickprefix="$", color="#7070aa"),
            xaxis=dict(color="#9090aa"),
            margin=dict(t=30, b=20, l=10, r=10),
            height=320,
            showlegend=False,
            title=dict(
                text="Same Listing · Different Neighbourhood · Different Price",
                font=dict(color="#9090aa", size=12, family="DM Sans"),
                x=0.5,
            ),
        )
        st.plotly_chart(fig3, use_container_width=True)
        st.dataframe(cdf, use_container_width=True, hide_index=True)
