"""
03_synthetic/synthetic_generator.py
=====================================
Generates ~1,750 rows of synthetic Bangalore real-estate data.

Philosophy — matches the raw scraper output
--------------------------------------------
Synthetic rows mimic what a REAL scraper would produce BEFORE cleaning:
  - Prices as strings: "₹45 L", "1.2 Cr", "₹12,500/month", "45,00,000"
  - Areas as strings:  "1200 sq.ft", "1,200 Sq.Ft.", "1200 - 1500 sq.ft"
  - BHK as strings:    "2 BHK", "3 BHK + Study", "2 Bedroom"
  - Floors as strings: "5 out of 12", "5th Floor", "Ground Floor", "G/12"
  - Locality typos:    "Whitfield", "white field", "Whitefield"
  - Mixed NaN patterns: some rows missing price, some missing area, etc.
  - Amenities as pipe-separated blobs: "Gym | Swimming Pool | Lift"
  - Furnishing as: "Fully Furnished", "fully furnished", "Full Furnished", "FF"

Edge cases injected (the whole point of synthetic data)
---------------------------------------------------------
  1. Peripheral/Suburban luxury — low-tier locality, absurdly high price
  2. Prime locality bargains — Koramangala with under-market old building
  3. Studio/1BHK underrepresentation
  4. Ultra-luxury villas (>5 Cr)
  5. Under-construction (no rent, lower price)
  6. High rent yield outliers (>7%)
  7. Low rent yield (<1.5%)
  8. Penthouses (top floor premium)
  9. Ground floor discount
  10. Affordable housing (small area, emerging)
  11. Mismatched data (rent listing with sale price present, or vice versa)

Output
------
    raw/synthetic.csv
"""

import os
import random
import hashlib
import logging
from datetime import datetime

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler("logs/synthetic.log"), logging.StreamHandler()],
)
log = logging.getLogger("synthetic")
os.makedirs("raw", exist_ok=True)
os.makedirs("logs", exist_ok=True)

rng = np.random.default_rng(42)
random.seed(42)

# ── Locality profiles (raw name variations intentionally mixed) ───────────────
# (locality_variants, tier, price_per_sqft_mean, rent_yield_pct_mean, lat, lon)
LOCALITIES = [
    (["Koramangala", "Koramangla", "koramangala"],                "Prime",       9500, 3.2, 12.9279, 77.6271),
    (["Indiranagar", "Indira Nagar", "indiranaga"],               "Prime",       9200, 3.0, 12.9784, 77.6408),
    (["Jayanagar", "Jayanagara"],                                 "Prime",       8800, 2.9, 12.9251, 77.5831),
    (["JP Nagar", "J P Nagar", "JP Nagara"],                     "Prime",       8000, 3.1, 12.9107, 77.5836),
    (["Sadashivanagar", "Sadashiva Nagar"],                       "Prime",      11000, 2.5, 13.0048, 77.5681),
    (["Malleshwaram", "Malleswaram", "Malleshwar"],               "Prime",       8500, 2.8, 12.9997, 77.5681),
    (["Basavanagudi", "Basavana Gudi"],                           "Prime",       8200, 2.9, 12.9422, 77.5737),
    (["Richmond Town"],                                           "Prime",      10000, 2.7, 12.9633, 77.5950),
    (["Whitefield", "Whitfield", "white field", "Whitefeild"],   "Established", 6800, 3.6, 12.9701, 77.7499),
    (["Electronic City", "E City", "Ecity", "Electronic city"],  "Established", 5200, 4.2, 12.8399, 77.6770),
    (["Hebbal"],                                                  "Established", 7200, 3.4, 13.0359, 77.5970),
    (["Marathahalli", "Maratha Halli", "Marathalli"],             "Established", 6200, 3.8, 12.9561, 77.7010),
    (["HSR Layout", "HSR", "H.S.R Layout"],                      "Established", 7800, 3.3, 12.9116, 77.6474),
    (["BTM Layout", "BTM", "B.T.M Layout"],                      "Established", 7000, 3.5, 12.9166, 77.6101),
    (["Bellandur", "Bellandur Lake Road"],                        "Established", 6500, 3.7, 12.9258, 77.6788),
    (["Sarjapur Road", "Sarjapur", "Sarjapura Road"],             "Established", 6000, 3.8, 12.8955, 77.6868),
    (["Bannerghatta Road", "Bannerghatta", "Bannergatta Road"],   "Established", 6200, 3.5, 12.8900, 77.5982),
    (["Yelahanka", "Yelahanka New Town"],                         "Established", 5800, 3.6, 13.1000, 77.5960),
    (["Rajajinagar", "Rajaji Nagar"],                             "Established", 8000, 3.0, 12.9947, 77.5548),
    (["Banashankari", "Bsk", "BSK"],                              "Established", 7200, 2.9, 12.9252, 77.5461),
    (["Hennur", "Hennur Road"],                                   "Emerging",    5000, 4.2, 13.0530, 77.6391),
    (["Thanisandra", "Thannisandra"],                             "Emerging",    4800, 4.4, 13.0621, 77.6288),
    (["Harlur"],                                                  "Emerging",    5500, 3.9, 12.9033, 77.6770),
    (["Kanakapura Road", "Kanakapura"],                           "Emerging",    4500, 4.0, 12.8559, 77.5596),
    (["Tumkur Road"],                                             "Emerging",    4200, 4.1, 13.0500, 77.5200),
    (["Devanahalli", "Devanhalli"],                               "Suburban",    3500, 4.0, 13.2487, 77.7160),
    (["Doddaballapur"],                                           "Suburban",    2800, 3.5, 13.2952, 77.5378),
    (["Hoskote"],                                                 "Suburban",    3000, 3.8, 13.0700, 77.7988),
    (["Bidadi"],                                                  "Suburban",    2600, 3.5, 12.8012, 77.3975),
    (["Nelamangala"],                                             "Suburban",    2400, 3.2, 13.1010, 77.3900),
]


# ── Raw string formatters (mimic scraper output) ──────────────────────────────
def fmt_price_sale(price_rupees: float) -> str:
    """Format sale price as a raw messy string like a scraper would produce."""
    if price_rupees is None:
        return None
    # Choose a random format
    formats = [
        lambda p: f"₹ {p/1e7:.2f} Cr",
        lambda p: f"₹{p/1e7:.1f} Cr",
        lambda p: f"₹ {p/1e5:.0f} L",
        lambda p: f"₹{p/1e5:.1f} Lakh",
        lambda p: f"₹ {int(p):,}",
        lambda p: f"{p/1e7:.2f} Crore",
        lambda p: f"₹ {p/1e5:.2f} L",
    ]
    fmt = random.choice(formats)
    return fmt(price_rupees)


def fmt_price_rent(monthly_rent: float) -> str:
    if monthly_rent is None:
        return None
    formats = [
        lambda r: f"₹ {int(r):,}/month",
        lambda r: f"₹{int(r):,} per month",
        lambda r: f"₹ {int(r):,}",
        lambda r: f"{int(r):,}/mo",
        lambda r: f"Rs. {int(r):,}",
        lambda r: f"₹ {int(r)/1000:.0f}K/month",
    ]
    return random.choice(formats)(monthly_rent)


def fmt_sqft(sqft: float) -> str:
    formats = [
        lambda s: f"{int(s)} sq.ft",
        lambda s: f"{int(s):,} Sq.Ft.",
        lambda s: f"{int(s)} sqft",
        lambda s: f"{int(s)} sq ft",
        lambda s: f"{int(s):,} sq.ft.",
        # Deliberately messy: range format
        lambda s: f"{int(s)} - {int(s * 1.05)} sq.ft",
        lambda s: f"{s:.0f} Sq.Ft",
    ]
    return random.choice(formats)(sqft)


def fmt_bhk(bhk: int, prop_type: str) -> str:
    if prop_type == "Studio":
        return random.choice(["Studio", "1 RK", "Studio Apartment", "Bachelor"])
    formats = [
        lambda b: f"{b} BHK",
        lambda b: f"{b} BHK Apartment",
        lambda b: f"{b} Bedroom",
        lambda b: f"{b} BHK + Study" if b >= 3 and random.random() < 0.2 else f"{b} BHK",
        lambda b: f"{b}BHK",
        lambda b: str(b),
    ]
    return random.choice(formats)(bhk)


def fmt_floor(floor_no: int, total_floors: int) -> str:
    if floor_no == 0:
        return random.choice(["Ground Floor", "G", "GF", "Ground", "0"])
    suffixes = {1: "st", 2: "nd", 3: "rd"}
    suf = suffixes.get(floor_no, "th")
    formats = [
        f"{floor_no} out of {total_floors}",
        f"{floor_no}{suf} Floor",
        f"{floor_no}/{total_floors}",
        f"{floor_no}{suf} of {total_floors}",
        str(floor_no),
        f"Floor {floor_no}",
    ]
    return random.choice(formats)


def fmt_furnishing(furnishing: str) -> str:
    variants = {
        "Fully-Furnished": [
            "Fully Furnished", "Fully-Furnished", "fully furnished",
            "Full Furnished", "FF", "Fully furnished"
        ],
        "Semi-Furnished": [
            "Semi Furnished", "Semi-Furnished", "semi furnished",
            "Partially Furnished", "SF", "Semi Furnised"
        ],
        "Unfurnished": [
            "Unfurnished", "Un-Furnished", "Not Furnished",
            "unfurnished", "Bare Shell", "UF"
        ],
    }
    return random.choice(variants.get(furnishing, [furnishing]))


def fmt_amenities(amenity_list: list) -> str:
    if not amenity_list:
        return None
    sep = random.choice([" | ", ", ", " / ", " ; ", "\n"])
    # Randomly add some noise
    if random.random() < 0.1:
        amenity_list.append("24*7 Water Supply")
    if random.random() < 0.1:
        amenity_list.append("Vaastu Compliant")
    return sep.join(amenity_list)


def fmt_age(age_years: float) -> str:
    if age_years == 0:
        return random.choice(["New Launch", "New Construction", "0 years", "New"])
    formats = [
        f"{int(age_years)} years old",
        f"{int(age_years)} Yrs",
        f"{int(age_years)} years",
        f"Built in {2024 - int(age_years)}",
        str(int(age_years)),
    ]
    return random.choice(formats)


def fmt_availability(avail: str) -> str:
    variants = {
        "Ready to Move": ["Ready to Move", "Ready To Move In", "Immediate", "Ready"],
        "Under Construction": ["Under Construction", "UC", "Under-Construction",
                               "Under Construction (Possession Dec 2026)"],
        "Within 6 Months": ["Within 6 Months", "6 Months", "6 months"],
        "Immediate": ["Immediate", "Immediately Available", "Ready to Move"],
    }
    return random.choice(variants.get(avail, [avail]))


# ── Scenario definitions ──────────────────────────────────────────────────────
SCENARIOS = [
    # Anomalous: Low-tier/Suburban area with absurd luxury pricing
    ("peripheral_luxury",  150, {"tier_filter": "Suburban", "ppsf_mult": 4.5, "prop_type": "Villa", "bhk_range": (4, 6)}),
    # Anomalous: Prime area, but suspiciously dirt cheap
    ("prime_bargain",      150, {"tier_filter": "Prime", "ppsf_mult": 0.25, "age_min": 25, "age_max": 45, "floor_no": 0}),
    # Anomalous: High rent yield (absurdly high ROI > 12%)
    ("high_yield",         150, {"yield_override": (12.0, 18.0), "tier_filter": "Established"}),
    # Anomalous: Extreme ultra luxury in random suburban locations
    ("ultra_luxury",       150, {"tier_filter": "Suburban", "ppsf_mult": 5.0, "bhk_range": (5, 8), "sqft_range": (5000, 15000), "prop_type": "Villa"}),
    # Anomalous: Micro-apartments commanding insane rent yields
    ("micro_luxury_rent",  100, {"bhk_range": (1, 1), "prop_type": "Studio", "sqft_range": (150, 300), "yield_override": (15.0, 25.0), "tier_filter": "Prime"}),
]


# ── Row generator ─────────────────────────────────────────────────────────────
AMENITY_POOL = [
    "Gym", "Swimming Pool", "Clubhouse", "Lift", "Power Backup",
    "24/7 Security", "Children's Play Area", "Visitor Parking",
    "Covered Parking", "Water Supply", "Intercom", "CCTV", "Park / Garden",
    "Rainwater Harvesting", "Gas Pipeline", "Indoor Games", "Jogging Track",
]

PROPERTY_TYPES = ["Apartment", "Villa", "Independent House", "Builder Floor", "Studio"]
FURNISHINGS    = ["Fully-Furnished", "Semi-Furnished", "Unfurnished"]
FACINGS        = ["North", "South", "East", "West", "North-East", "North-West",
                  "South-East", "South-West"]
AVAILABILITIES = ["Ready to Move", "Under Construction", "Within 6 Months", "Immediate"]
OWNERSHIP      = ["Freehold", "Leasehold", "Co-operative Society", "Power of Attorney"]
LISTING_BY     = ["Owner", "Broker", "Builder", "Developer"]
SOCIETY_NAMES  = [
    "Prestige Shantiniketan", "Brigade Millennium", "Sobha City",
    "Purva Riviera", "Salarpuria Sattva", "Embassy Springs",
    "Mahindra Windchimes", "RMZ Galleria", "Godrej Woodsman Estate",
    "Mantri Serene", "Nitesh Long Island", "DivyaSree Republic of Whitefield",
    "Sri Sai Enclave", "Green Valley Residency", "Royal Heights",
    "Golden Park", "Silver Towers", "Blue Meadows", None, None, None,
]


def make_uid(i):
    return "SYN_" + hashlib.md5(f"syn_{i}_{random.random()}".encode()).hexdigest()[:12]


def pick_locality(tier_filter=None):
    pool = [l for l in LOCALITIES
            if tier_filter is None or l[1] == tier_filter] or LOCALITIES
    # Weight toward established for realism
    weights = [{"Prime": 2.0, "Established": 2.5,
                "Emerging": 1.5, "Suburban": 1.0}.get(l[1], 1.0) for l in pool]
    total = sum(weights)
    r = random.uniform(0, total)
    cumulative = 0
    for loc, w in zip(pool, weights):
        cumulative += w
        if r <= cumulative:
            return loc
    return pool[0]


def generate_row(i: int, scenario: str, ov: dict) -> dict:
    row = {
        "source":              "synthetic",
        "listing_url":         None,
        "scraped_at":          datetime.utcnow().isoformat(),
        "fetch_error":         None,
        "is_synthetic":        "1",
        "synthetic_scenario":  scenario,
    }

    # ── Locality
    loc_data = pick_locality(ov.get("tier_filter"))
    locality_variants, tier, ppsf_base, yield_base, lat, lon = loc_data
    raw_locality = random.choice(locality_variants)  # intentional typo/variant

    # ── Property type
    pt = ov.get("prop_type")
    if not pt:
        pt = random.choices(
            PROPERTY_TYPES,
            weights=[0.60, 0.10, 0.15, 0.10, 0.05]
        )[0]

    # ── BHK
    bhk_range = ov.get("bhk_range", (1, 4))
    bhk = 1 if pt == "Studio" else random.randint(*bhk_range)

    # ── Sqft
    sqft_range = ov.get("sqft_range")
    if sqft_range:
        sqft = rng.uniform(*sqft_range)
    else:
        base = {1: 550, 2: 950, 3: 1400, 4: 2000, 5: 3000, 6: 4500}.get(bhk, 1000)
        sqft = max(250, float(rng.normal(base, base * 0.15)))

    # ── Floor
    total_floors = random.randint(2, 24)
    floor_frac_ov = ov.get("floor_frac")
    floor_no_ov   = ov.get("floor_no")
    if floor_frac_ov:
        floor_no = max(0, int(rng.uniform(*floor_frac_ov) * total_floors))
    elif floor_no_ov is not None:
        floor_no = floor_no_ov
    else:
        floor_no = random.randint(0, total_floors)

    # ── Furnishing
    furnishing_raw = {
        "Fully-Furnished": 0.25, "Semi-Furnished": 0.35, "Unfurnished": 0.40
    }
    furnishing = random.choices(list(furnishing_raw), weights=list(furnishing_raw.values()))[0]

    # ── Age
    age_min = ov.get("age_min", 0)
    age_max = ov.get("age_max", 30)
    age_yrs = rng.uniform(age_min, age_max) if age_max > age_min else age_min

    # ── Availability
    avail = ov.get("availability",
                   random.choices(AVAILABILITIES, weights=[0.55, 0.20, 0.15, 0.10])[0])

    # ── Amenities
    n_amenities = max(0, int(rng.normal(
        {"Prime": 9, "Established": 6, "Emerging": 3, "Suburban": 2}.get(tier, 4), 2
    )))
    amenities_selected = random.sample(AMENITY_POOL, min(n_amenities, len(AMENITY_POOL)))

    # ── Price calculation
    ppsf_mult = ov.get("ppsf_mult", 1.0)
    ppsf      = max(1000, float(rng.normal(ppsf_base * ppsf_mult, ppsf_base * 0.1)))
    # Floor premium
    ppsf *= 1.0 + (floor_no * 0.005) - (0.01 if floor_no == 0 else 0)
    # Furnishing premium
    ppsf *= {"Fully-Furnished": 1.12, "Semi-Furnished": 1.06, "Unfurnished": 1.0}.get(furnishing, 1.0)
    # Age discount
    ppsf *= max(0.5, 1.0 - age_yrs * 0.008)

    asking_price = ppsf * sqft

    # ── Rent
    yield_ov = ov.get("yield_override")
    if yield_ov:
        rent_yield_pct = rng.uniform(*yield_ov)
    else:
        rent_yield_pct = max(0.5, float(rng.normal(yield_base, 0.5)))
        if bhk == 1 or pt == "Studio":
            rent_yield_pct *= 1.15

    monthly_rent = (asking_price * rent_yield_pct / 100) / 12

    # ── Listing type
    listing_type = random.choices(["sale", "rent"], weights=[0.70, 0.30])[0]

    # ── Inject messiness into all raw output fields
    row["raw_h1"] = (
        f"{fmt_bhk(bhk, pt)} {pt} for "
        f"{'Sale' if listing_type == 'sale' else 'Rent'} in "
        f"{raw_locality}, Bangalore"
    )
    row["raw_page_title"] = row["raw_h1"] + " | Synthetic"
    row["listing_type"]   = listing_type

    if listing_type == "sale" and not ov.get("no_rent"):
        row["raw_price"] = fmt_price_sale(asking_price)
    elif listing_type == "rent":
        row["raw_price"] = fmt_price_rent(monthly_rent)
        # Intentionally sometimes also present sale price (messy)
        if random.random() < 0.1:
            row["raw_price_secondary"] = fmt_price_sale(asking_price)
    elif ov.get("no_rent"):
        row["raw_price"] = fmt_price_sale(asking_price)

    # Randomly null price (missing data simulation)
    if random.random() < 0.03:
        row["raw_price"] = None

    # Overview items blob — messy mix of detail pairs
    detail_pairs = [
        f"Area :: {fmt_sqft(sqft)}",
        f"Bedrooms :: {fmt_bhk(bhk, pt)}",
        f"Bathrooms :: {random.randint(1, bhk)}",
        f"Balconies :: {random.randint(0, min(bhk, 3))}",
        f"Floor :: {fmt_floor(floor_no, total_floors)}",
        f"Total Floors :: {total_floors}",
        f"Furnishing :: {fmt_furnishing(furnishing)}",
        f"Facing :: {random.choice(FACINGS)}",
        f"Age :: {fmt_age(age_yrs)}",
        f"Availability :: {fmt_availability(avail)}",
        f"Ownership :: {random.choice(OWNERSHIP)}",
        f"Listed By :: {random.choice(LISTING_BY)}",
        f"Parking :: {random.randint(0, bhk)}",
        f"RERA :: {'Yes' if random.random() < 0.7 else 'No'}",
    ]
    # Randomly drop some rows (simulates missing fields)
    n_drop = random.randint(0, 4)
    for _ in range(n_drop):
        if detail_pairs:
            detail_pairs.pop(random.randint(0, len(detail_pairs) - 1))
    # Randomly add some garbage
    if random.random() < 0.1:
        detail_pairs.append("Report :: Report this listing")

    row["raw_overview_items"] = " ||| ".join(detail_pairs)
    row["raw_address_block"]  = f"{raw_locality}, Bangalore, Karnataka"
    row["raw_amenities_blob"] = fmt_amenities(amenities_selected)
    row["raw_breadcrumb"]     = (
        f"Home > Bangalore > {raw_locality} > "
        f"{'Buy' if listing_type == 'sale' else 'Rent'} > {fmt_bhk(bhk, pt)}"
    )

    # Society name (sometimes None)
    society = random.choice(SOCIETY_NAMES)
    if society:
        row["raw_meta_og_site_name"] = society

    # Lat/lon as raw strings (sometimes present, sometimes not)
    if random.random() < 0.6:
        # Inject noise into coordinates
        row["raw_attr_data-lat"] = str(round(lat + rng.normal(0, 0.005), 6))
        row["raw_attr_data-lng"] = str(round(lon + rng.normal(0, 0.005), 6))

    # Maintenance charge (random appearance)
    if random.random() < 0.4:
        mc = int(rng.uniform(500, 8000))
        row["raw_maintenance"] = random.choice([
            f"₹ {mc}/month", f"₹{mc}", f"{mc} per month", str(mc)
        ])

    # Randomly inject a fetch error for a small fraction (simulates real-world failures)
    if random.random() < 0.02:
        row["fetch_error"] = random.choice([
            "ConnectionError: Max retries exceeded",
            "HTTPError: 403 Forbidden",
            "Timeout: 15s exceeded",
        ])
        row["raw_price"] = None
        row["raw_overview_items"] = None

    return row


# ── Run ───────────────────────────────────────────────────────────────────────
def run():
    all_rows = []
    idx = 0

    for scenario, n_rows, overrides in SCENARIOS:
        log.info(f"Scenario '{scenario}': generating {n_rows} rows …")
        for _ in range(n_rows):
            row = generate_row(idx, scenario, overrides)
            all_rows.append(row)
            idx += 1
        log.info(f"  Done. Total so far: {len(all_rows)}")

    df = pd.DataFrame(all_rows)

    out_path = "raw/synthetic.csv"
    df.to_csv(out_path, index=False)
    log.info(f"Synthetic saved: {len(df)} rows → {out_path}")

    print(f"\nShape: {df.shape}")
    print(f"\nScenario distribution:")
    print(df["synthetic_scenario"].value_counts().to_string())
    print(f"\nSample raw_price values (messy as intended):")
    print(df["raw_price"].dropna().sample(10).tolist())
    print(f"\nSample raw_overview_items:")
    print(df["raw_overview_items"].dropna().iloc[0])

    return df


if __name__ == "__main__":
    run()