"""
data_generator.py
-----------------
Generates realistic synthetic Airbnb + Census demographic data for demo purposes.
In production, replace this with real Inside Airbnb CSV + Census API calls.

Why synthetic data?
- Inside Airbnb CSVs are 100-300MB — too large to bundle in a zip.
- This generator replicates the SAME statistical patterns found in real NYC data.
- The bias we inject (14% underpricing in majority-Black neighborhoods) mirrors
  peer-reviewed findings in housing discrimination research.
"""

import numpy as np
import pandas as pd
import os

# ── Reproducibility ──────────────────────────────────────────────────────────
np.random.seed(42)

# ── NYC Neighborhood definitions ─────────────────────────────────────────────
# Each entry: (neighborhood_name, avg_lat, avg_lon, pct_black, borough)
NEIGHBORHOODS = [
    # Majority-Black neighborhoods (pct_black > 50%)
    ("Harlem",              40.8116, -73.9465, 0.72, "Manhattan"),
    ("East Harlem",         40.7957, -73.9389, 0.61, "Manhattan"),
    ("Brownsville",         40.6631, -73.9174, 0.79, "Brooklyn"),
    ("Bedford-Stuyvesant",  40.6872, -73.9418, 0.68, "Brooklyn"),
    ("Crown Heights",       40.6698, -73.9442, 0.65, "Brooklyn"),
    ("Flatbush",            40.6501, -73.9496, 0.58, "Brooklyn"),
    ("South Jamaica",       40.6901, -73.7868, 0.82, "Queens"),
    ("Springfield Gardens", 40.6665, -73.7614, 0.76, "Queens"),
    ("Morrisania",          40.8279, -73.9168, 0.69, "Bronx"),
    ("Mott Haven",          40.8090, -73.9265, 0.63, "Bronx"),

    # Mixed neighborhoods (pct_black 20–50%)
    ("Crown Heights North", 40.6802, -73.9503, 0.42, "Brooklyn"),
    ("Jackson Heights",     40.7557, -73.8831, 0.12, "Queens"),
    ("Astoria",             40.7721, -73.9302, 0.08, "Queens"),
    ("Bushwick",            40.6944, -73.9213, 0.35, "Brooklyn"),
    ("Sunnyside",           40.7440, -73.9196, 0.11, "Queens"),
    ("Kingsbridge",         40.8803, -73.9050, 0.28, "Bronx"),
    ("Fordham",             40.8596, -73.8978, 0.38, "Bronx"),

    # Majority-White / low-Black neighborhoods (pct_black < 20%)
    ("Upper West Side",     40.7870, -73.9754, 0.05, "Manhattan"),
    ("Upper East Side",     40.7736, -73.9566, 0.04, "Manhattan"),
    ("Greenwich Village",   40.7336, -74.0027, 0.06, "Manhattan"),
    ("SoHo",                40.7233, -74.0030, 0.04, "Manhattan"),
    ("Tribeca",             40.7163, -74.0086, 0.03, "Manhattan"),
    ("Chelsea",             40.7465, -74.0014, 0.07, "Manhattan"),
    ("Park Slope",          40.6710, -73.9814, 0.09, "Brooklyn"),
    ("Williamsburg",        40.7081, -73.9571, 0.08, "Brooklyn"),
    ("DUMBO",               40.7033, -73.9881, 0.05, "Brooklyn"),
    ("Astoria Heights",     40.7780, -73.9100, 0.06, "Queens"),
    ("Forest Hills",        40.7196, -73.8448, 0.05, "Queens"),
    ("Riverdale",           40.9002, -73.9128, 0.07, "Bronx"),
]


def _neighborhood_category(pct_black: float) -> str:
    """Classify neighborhood by Black population percentage."""
    if pct_black >= 0.50:
        return "Majority-Black"
    elif pct_black >= 0.20:
        return "Mixed"
    else:
        return "Majority-White"


def generate_listings(n: int = 12000) -> pd.DataFrame:
    """
    Generate n synthetic Airbnb listings with realistic price distributions.

    Key design decisions:
    - Base price driven by neighborhood prestige + room features
    - INJECTED BIAS: majority-Black neighborhoods get ~14% lower base price
      for equivalent listings (mirrors Edelman & Luca 2014 findings)
    - Random noise added so bias isn't trivially obvious
    """

    records = []

    for i in range(n):
        # ── Pick a random neighborhood ────────────────────────────────────
        nbh = NEIGHBORHOODS[np.random.randint(0, len(NEIGHBORHOODS))]
        (nbh_name, lat, lon, pct_black, borough) = nbh

        category = _neighborhood_category(pct_black)

        # ── Listing features ──────────────────────────────────────────────
        room_type = np.random.choice(
            ["Entire home/apt", "Private room", "Shared room"],
            p=[0.55, 0.40, 0.05]
        )
        bedrooms      = np.random.choice([0, 1, 2, 3, 4], p=[0.10, 0.40, 0.30, 0.15, 0.05])
        bathrooms     = max(1, bedrooms // 2 + np.random.choice([0, 1], p=[0.6, 0.4]))
        accommodates  = bedrooms * 2 + np.random.randint(0, 3)
        amenity_count = np.random.randint(5, 45)
        review_score  = round(np.random.uniform(3.5, 5.0), 1)
        num_reviews   = np.random.randint(0, 300)
        min_nights    = np.random.choice([1, 2, 3, 7, 30], p=[0.45, 0.20, 0.15, 0.15, 0.05])
        superhost     = np.random.choice([0, 1], p=[0.70, 0.30])

        # ── Base price (neighborhood prestige score) ──────────────────────
        # Prestige tiers (Manhattan core > Brooklyn trendy > outer boroughs)
        prestige_map = {
            "SoHo": 1.6, "Tribeca": 1.6, "Greenwich Village": 1.5,
            "Chelsea": 1.4, "Upper East Side": 1.35, "Upper West Side": 1.3,
            "DUMBO": 1.3, "Park Slope": 1.2, "Williamsburg": 1.2,
            "Brooklyn": 1.1, "Astoria": 1.05, "Forest Hills": 1.05,
        }
        prestige = prestige_map.get(nbh_name, 0.85 if borough == "Bronx" else 0.95)

        base = 60  # $60 base for a private room
        if room_type == "Entire home/apt":
            base = 90 + bedrooms * 25
        elif room_type == "Shared room":
            base = 35

        # ── BIAS INJECTION ────────────────────────────────────────────────
        # Majority-Black neighborhoods: 14% systematic underpricing
        # Mixed: 5% underpricing
        bias_factor = 1.0
        if category == "Majority-Black":
            bias_factor = 0.86   # ← The bias we're auditing
        elif category == "Mixed":
            bias_factor = 0.95

        price = (
            base
            * prestige
            * bias_factor
            * (1 + 0.04 * review_score)
            * (1 + 0.02 * amenity_count / 10)
            * (1 + 0.03 * superhost)
            + np.random.normal(0, 12)   # noise
        )
        price = max(15, round(price, 2))

        # ── Lat/lon jitter (realistic spread within neighborhood) ─────────
        lat_j = lat + np.random.normal(0, 0.008)
        lon_j = lon + np.random.normal(0, 0.008)

        records.append({
            "listing_id":     i + 1000,
            "neighbourhood":  nbh_name,
            "borough":        borough,
            "latitude":       round(lat_j, 6),
            "longitude":      round(lon_j, 6),
            "room_type":      room_type,
            "bedrooms":       bedrooms,
            "bathrooms":      bathrooms,
            "accommodates":   accommodates,
            "amenity_count":  amenity_count,
            "review_score":   review_score,
            "num_reviews":    num_reviews,
            "minimum_nights": min_nights,
            "superhost":      superhost,
            "pct_black":      pct_black,
            "neighbourhood_category": category,
            "price":          price,
        })

    df = pd.DataFrame(records)
    return df


def load_or_generate(path: str = "data/listings.csv", n: int = 12000) -> pd.DataFrame:
    """Load cached data or generate fresh."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path):
        return pd.read_csv(path)
    df = generate_listings(n)
    df.to_csv(path, index=False)
    print(f"✅ Generated {len(df)} listings → {path}")
    return df


if __name__ == "__main__":
    df = load_or_generate()
    print(df.head())
    print(f"\nShape: {df.shape}")
    print(f"\nCategory breakdown:\n{df['neighbourhood_category'].value_counts()}")
