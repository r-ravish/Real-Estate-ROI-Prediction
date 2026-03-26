"""
05_feature_schema.py
====================
Canonical feature schema for the Bangalore Real Estate ROI dataset.
All scrapers, Kaggle loaders, and synthetic generators must map their
output to these exact column names before saving to CSV.

ROI Target
----------
  roi_annual_pct  = (annual_rent / asking_price) * 100
  If rent is unknown, leave NaN — it can be imputed/joined later.

Column Glossary
---------------
STRUCTURAL
  source            : str   – data origin (magicbricks / 99acres / housing / nobroker / squareyards / commonfloor / proptiger / kaggle_* / synthetic)
  listing_id        : str   – unique ID within the source
  listing_url       : str   – full URL of original listing (NaN for synthetic)
  listing_type      : str   – "sale" | "rent"
  property_type     : str   – Apartment | Villa | Independent House | Studio | Plot | Builder Floor
  society_name      : str   – apartment complex / project name (NaN if standalone)
  bhk               : int   – number of bedrooms
  bathrooms         : int
  balconies         : int
  total_sqft        : float – total area in sqft (built-up or super-built-up; note in area_type)
  carpet_sqft       : float – carpet area if separately listed (else NaN)
  area_type         : str   – "built_up" | "super_built_up" | "carpet" | "plot"
  floor_no          : int   – floor number of the unit (0 = ground)
  total_floors      : int   – total floors in the building
  floor_fraction    : float – floor_no / total_floors  [DERIVED]
  facing            : str   – North | South | East | West | NE | NW | SE | SW
  furnishing        : str   – Unfurnished | Semi-Furnished | Fully-Furnished
  property_age_yrs  : float – age of property in years (0 = new launch)
  age_category      : str   – New(<5) | Mid(5-15) | Old(>15)  [DERIVED]
  availability      : str   – Ready to Move | Under Construction | Immediate | Within 6 Months
  possession_date   : str   – expected possession (YYYY-MM format for new projects)
  ownership_type    : str   – Freehold | Leasehold | Co-operative Society | Power of Attorney
  rera_registered   : int   – 1/0
  listing_by        : str   – Owner | Broker | Builder

AMENITIES (binary 0/1)
  has_gym           : int
  has_pool          : int
  has_clubhouse     : int
  has_lift          : int
  has_power_backup  : int
  has_security      : int
  has_park          : int
  has_children_play : int
  has_visitor_parking: int
  has_covered_parking: int
  parking_count     : int   – number of parking slots
  has_water_supply  : int   – 24/7 water supply stated
  has_intercom      : int
  has_cctv          : int
  has_gas_pipeline  : int
  has_rainwater_harvest: int
  amenity_score     : int   – sum of all binary amenity cols  [DERIVED]

FINANCIAL
  asking_price      : float – ₹ (sale price; NaN for pure-rental listings)
  monthly_rent      : float – ₹/month (NaN for pure-sale listings)
  price_per_sqft    : float – asking_price / total_sqft  [DERIVED]
  rent_per_sqft     : float – monthly_rent / total_sqft  [DERIVED]
  annual_rent       : float – monthly_rent * 12  [DERIVED]
  roi_annual_pct    : float – (annual_rent / asking_price) * 100  [DERIVED / TARGET]
  maintenance_monthly: float – ₹/month maintenance charge (NaN if unknown)

LOCATION
  locality          : str   – Bangalore neighborhood (Whitefield, Indiranagar, …)
  subarea           : str   – more specific subarea if available
  city              : str   – always "Bangalore"
  pincode           : str
  latitude          : float
  longitude         : float
  locality_tier     : str   – Prime | Established | Emerging | Suburban | Peripheral
                              (assigned via LOCALITY_TIER_MAP below)

PROXIMITY (km, computed externally or from listing text)
  dist_metro_km         : float – distance to nearest metro station
  dist_city_center_km   : float – distance to MG Road / CBD
  dist_airport_km       : float – distance to KIA (Kempegowda International)
  dist_nearest_it_park_km: float – nearest major IT park
  dist_nearest_school_km : float – nearest top-rated school
  dist_nearest_hospital_km: float – nearest major hospital
  dist_nearest_mall_km   : float – nearest shopping mall
  dist_orr_km           : float – distance to Outer Ring Road
  schools_within_3km    : int   – count of schools within 3 km radius
  hospitals_within_3km  : int   – count of hospitals within 3 km radius

MARKET
  days_on_market    : int   – how long listing has been live (NaN if unknown)
  price_negotiable  : int   – 1/0 (if listing says negotiable)
  views_count       : int   – listing view count if exposed by site

SCRAPED METADATA
  scraped_at        : str   – ISO timestamp of scrape
"""

# ── Locality tier map (expand as needed) ──────────────────────────────────────
LOCALITY_TIER_MAP = {
    # Prime / Luxury
    "Indiranagar": "Prime",
    "Koramangala": "Prime",
    "Jayanagar": "Prime",
    "JP Nagar": "Prime",
    "Basavanagudi": "Prime",
    "Sadashivanagar": "Prime",
    "Malleshwaram": "Prime",
    "Richmond Town": "Prime",
    "UB City": "Prime",

    # Established / Mid-Premium
    "Whitefield": "Established",
    "Electronic City": "Established",
    "Hebbal": "Established",
    "Manyata Tech Park": "Established",
    "Marathahalli": "Established",
    "HSR Layout": "Established",
    "BTM Layout": "Established",
    "Bellandur": "Established",
    "Sarjapur Road": "Established",
    "Bannerghatta Road": "Established",
    "Yelahanka": "Established",
    "Rajajinagar": "Established",
    "Banashankari": "Established",
    "Vijayanagar": "Established",

    # Emerging
    "Hennur": "Emerging",
    "Thanisandra": "Emerging",
    "Kogilu": "Emerging",
    "Harlur": "Emerging",
    "Kanakapura Road": "Emerging",
    "Tumkur Road": "Emerging",
    "Attibele": "Emerging",
    "Jigani": "Emerging",
    "Bagalur": "Emerging",

    # Suburban
    "Devanahalli": "Suburban",
    "Doddaballapur": "Suburban",
    "Bidadi": "Suburban",
    "Ramanagara": "Suburban",
    "Nelamangala": "Suburban",
    "Hoskote": "Suburban",
    "Anekal": "Suburban",
}

# ── IT park coordinates (for distance calc) ───────────────────────────────────
IT_PARKS = {
    "ITPL Whitefield":    (12.9849, 77.7480),
    "Manyata Tech Park":  (13.0475, 77.6202),
    "Electronic City":    (12.8399, 77.6770),
    "Bagmane Tech Park":  (12.9600, 77.6432),
    "Prestige Tech Park": (12.9130, 77.6874),
    "RMZ Ecospace":       (12.9171, 77.6871),
    "Embassy Manyata":    (13.0513, 77.6215),
}

# ── Metro stations (Phase 1+2, approximate coords) ───────────────────────────
METRO_STATIONS = {
    "MG Road":          (12.9756, 77.6069),
    "Indiranagar":      (12.9784, 77.6408),
    "Whitefield":       (12.9857, 77.7478),
    "Byappanahalli":    (12.9988, 77.6388),
    "Yeshwanthpur":     (13.0275, 77.5430),
    "Hebbal":           (13.0351, 77.5974),
    "Nagasandra":       (13.0498, 77.5145),
    "Yelahanka":        (13.1000, 77.5960),
    "Silk Board":       (12.9177, 77.6228),
    "HSR Layout":       (12.9116, 77.6474),
    "Bommanahalli":     (12.8916, 77.6414),
    "Electronic City":  (12.8456, 77.6603),
    "Kengeri":          (12.9088, 77.4820),
    "Mysuru Road":      (12.9580, 77.5228),
    "Rajajinagar":      (12.9947, 77.5548),
    "Majestic":         (12.9767, 77.5713),
    "Vijayanagar":      (12.9715, 77.5261),
}

# ── Canonical dtype hints (for merge pipeline) ────────────────────────────────
DTYPE_MAP = {
    "bhk": "Int64",
    "bathrooms": "Int64",
    "balconies": "Int64",
    "total_sqft": "float64",
    "carpet_sqft": "float64",
    "floor_no": "Int64",
    "total_floors": "Int64",
    "floor_fraction": "float64",
    "asking_price": "float64",
    "monthly_rent": "float64",
    "price_per_sqft": "float64",
    "rent_per_sqft": "float64",
    "annual_rent": "float64",
    "roi_annual_pct": "float64",
    "maintenance_monthly": "float64",
    "latitude": "float64",
    "longitude": "float64",
    "dist_metro_km": "float64",
    "dist_city_center_km": "float64",
    "dist_airport_km": "float64",
    "dist_nearest_it_park_km": "float64",
    "dist_nearest_school_km": "float64",
    "dist_nearest_hospital_km": "float64",
    "dist_nearest_mall_km": "float64",
    "dist_orr_km": "float64",
    "schools_within_3km": "Int64",
    "hospitals_within_3km": "Int64",
    "has_gym": "Int64",
    "has_pool": "Int64",
    "has_clubhouse": "Int64",
    "has_lift": "Int64",
    "has_power_backup": "Int64",
    "has_security": "Int64",
    "has_park": "Int64",
    "has_children_play": "Int64",
    "has_visitor_parking": "Int64",
    "has_covered_parking": "Int64",
    "parking_count": "Int64",
    "has_water_supply": "Int64",
    "has_intercom": "Int64",
    "has_cctv": "Int64",
    "has_gas_pipeline": "Int64",
    "has_rainwater_harvest": "Int64",
    "amenity_score": "Int64",
    "rera_registered": "Int64",
    "days_on_market": "Int64",
    "price_negotiable": "Int64",
    "views_count": "Int64",
    "property_age_yrs": "float64",
}

ALL_COLUMNS = list(DTYPE_MAP.keys()) + [
    "source", "listing_id", "listing_url", "listing_type", "property_type",
    "society_name", "area_type", "age_category", "availability", "possession_date",
    "ownership_type", "listing_by", "facing", "furnishing", "locality",
    "subarea", "city", "pincode", "locality_tier", "scraped_at"
]