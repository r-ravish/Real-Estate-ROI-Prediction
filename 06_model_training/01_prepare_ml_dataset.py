"""
01_prepare_ml_dataset.py
========================
Resolves ALL data issues from 01_data_issues.md and produces
a clean, ML-ready dataset at  final/ml_ready_dataset.csv

Issues resolved:
  1. Compute roi_annual_pct target column
  2. Filter corrupt price / rent / price_per_sqft rows
  3. Fix double encoding (drop OHE columns, keep label-encoded)
  4. Drop leaky features (monthly_rent, asking_price, derived cols)
  5. Compute 5 proximity distance features from lat/lon
  6. Compute amenity_score
  7. Drop redundant log columns
  8. Drop source_encoded metadata
  9. Final validation & save

Input : final/cleaned_dataset.csv  (14,320 × 75)
Output: final/ml_ready_dataset.csv (~12,500 × ~32)
"""

import os
import sys
import time
import numpy as np
import pandas as pd
from math import radians, sin, cos, sqrt, atan2

# ────────────────────────────────────────────────────────────────────────────────
# Setup paths
# ────────────────────────────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INPUT_CSV    = os.path.join(PROJECT_ROOT, "final", "cleaned_dataset.csv")
OUTPUT_CSV   = os.path.join(PROJECT_ROOT, "final", "ml_ready_dataset.csv")

# ────────────────────────────────────────────────────────────────────────────────
# Reference coordinates from 05_feature_schema.py
# ────────────────────────────────────────────────────────────────────────────────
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

IT_PARKS = {
    "ITPL Whitefield":    (12.9849, 77.7480),
    "Manyata Tech Park":  (13.0475, 77.6202),
    "Electronic City":    (12.8399, 77.6770),
    "Bagmane Tech Park":  (12.9600, 77.6432),
    "Prestige Tech Park": (12.9130, 77.6874),
    "RMZ Ecospace":       (12.9171, 77.6871),
    "Embassy Manyata":    (13.0513, 77.6215),
}

# Fixed reference points
MG_ROAD_COORDS  = (12.9756, 77.6069)   # CBD center
AIRPORT_COORDS  = (13.1979, 77.7063)   # Kempegowda International Airport
ORR_REF_COORDS  = (12.9565, 77.6961)   # Outer Ring Road reference


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance between two GPS points in km."""
    R = 6371.0  # Earth radius
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = sin(dlat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
    return R * 2 * atan2(sqrt(a), sqrt(1 - a))


def log_step(step_num, title, before_rows, after_rows=None, extra=""):
    """Pretty-print a processing step."""
    print(f"\n{'='*60}")
    print(f"  STEP {step_num}: {title}")
    print(f"{'='*60}")
    if after_rows is not None:
        dropped = before_rows - after_rows
        print(f"  Rows: {before_rows:,} → {after_rows:,}  (dropped {dropped:,})")
    else:
        print(f"  Rows: {before_rows:,}")
    if extra:
        print(f"  {extra}")


# ════════════════════════════════════════════════════════════════════════════════
# MAIN PIPELINE
# ════════════════════════════════════════════════════════════════════════════════
def main():
    t0 = time.time()
    print("=" * 60)
    print("  BANGALORE ROI — ML DATASET PREPARATION PIPELINE")
    print("=" * 60)

    # ── Load ──────────────────────────────────────────────────────────────────
    df = pd.read_csv(INPUT_CSV)
    initial_rows = len(df)
    initial_cols = df.shape[1]
    print(f"\n  Loaded: {INPUT_CSV}")
    print(f"  Shape : {initial_rows:,} rows × {initial_cols} columns")
    print(f"  Nulls : {df.isnull().sum().sum()}")

    # ══════════════════════════════════════════════════════════════════════════
    # ISSUE 2: Filter corrupt price/rent/sqft values
    # ══════════════════════════════════════════════════════════════════════════
    before = len(df)
    df = df[
        (df["asking_price"]   > 500_000)  &   # Min ₹5 Lakh sale price
        (df["monthly_rent"]   > 1_000)    &   # Min ₹1,000/month rent
        (df["price_per_sqft"] > 1_500)    &   # Min ₹1,500/sqft
        (df["price_per_sqft"] < 150_000)      # Max ₹1.5L/sqft (ultra-luxury cap)
    ].copy()
    log_step(1, "Filter corrupt price/rent/sqft values", before, len(df),
             f"Thresholds: price>₹5L, rent>₹1K/mo, ₹1.5K<pps<₹1.5L")

    # ══════════════════════════════════════════════════════════════════════════
    # ISSUE 1: Compute roi_annual_pct (THE TARGET)
    # ══════════════════════════════════════════════════════════════════════════
    before = len(df)
    df["roi_annual_pct"] = (df["monthly_rent"] * 12 / df["asking_price"]) * 100

    # Print pre-clip stats
    print(f"\n  ROI before clipping:")
    print(f"    Mean  : {df['roi_annual_pct'].mean():.4f}%")
    print(f"    Median: {df['roi_annual_pct'].median():.4f}%")
    print(f"    Min   : {df['roi_annual_pct'].min():.4f}%")
    print(f"    Max   : {df['roi_annual_pct'].max():.4f}%")

    # Clip extreme outliers at 1st and 99th percentile
    p01 = df["roi_annual_pct"].quantile(0.01)
    p99 = df["roi_annual_pct"].quantile(0.99)
    df = df[(df["roi_annual_pct"] >= p01) & (df["roi_annual_pct"] <= p99)].copy()

    log_step(2, "Compute roi_annual_pct & clip 1st–99th percentile", before, len(df),
             f"Clipped range: {p01:.2f}% – {p99:.2f}%")

    print(f"\n  ROI after clipping:")
    print(f"    Mean  : {df['roi_annual_pct'].mean():.4f}%")
    print(f"    Median: {df['roi_annual_pct'].median():.4f}%")
    print(f"    Std   : {df['roi_annual_pct'].std():.4f}%")
    print(f"    Min   : {df['roi_annual_pct'].min():.4f}%")
    print(f"    Max   : {df['roi_annual_pct'].max():.4f}%")

    # ══════════════════════════════════════════════════════════════════════════
    # ISSUE 6: Compute amenity_score
    # ══════════════════════════════════════════════════════════════════════════
    amenity_cols = [c for c in df.columns if c.startswith("has_")]
    df["amenity_score"] = df[amenity_cols].sum(axis=1)
    log_step(3, "Compute amenity_score", len(df),
             extra=f"Summed {len(amenity_cols)} has_* columns → amenity_score"
                   f"\n  Range: {df['amenity_score'].min()} – {df['amenity_score'].max()}"
                   f", Mean: {df['amenity_score'].mean():.1f}")

    # ══════════════════════════════════════════════════════════════════════════
    # ISSUE 5: Compute proximity distance features from lat/lon
    # ══════════════════════════════════════════════════════════════════════════
    print(f"\n{'='*60}")
    print(f"  STEP 4: Compute 5 distance features from lat/lon")
    print(f"{'='*60}")
    print(f"  Computing haversine distances for {len(df):,} rows...")
    print(f"  Reference: {len(METRO_STATIONS)} metro stations, {len(IT_PARKS)} IT parks")

    metro_coords = np.array(list(METRO_STATIONS.values()))   # (17, 2)
    it_coords    = np.array(list(IT_PARKS.values()))          # (7, 2)

    # Vectorized haversine using numpy for speed
    def haversine_vectorized(lat1, lon1, lat2_arr, lon2_arr):
        """Compute distance from a single point to array of points (all in degrees)."""
        R = 6371.0
        lat1_r = np.radians(lat1)
        lon1_r = np.radians(lon1)
        lat2_r = np.radians(lat2_arr)
        lon2_r = np.radians(lon2_arr)

        dlat = lat2_r - lat1_r
        dlon = lon2_r - lon1_r

        a = np.sin(dlat / 2) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2) ** 2
        return R * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))

    dist_metro    = np.zeros(len(df))
    dist_it       = np.zeros(len(df))
    dist_center   = np.zeros(len(df))
    dist_airport  = np.zeros(len(df))
    dist_orr      = np.zeros(len(df))

    lats = df["latitude"].values
    lons = df["longitude"].values

    t_dist = time.time()
    for i in range(len(df)):
        lat, lon = lats[i], lons[i]

        # Nearest metro station
        metro_dists = haversine_vectorized(lat, lon, metro_coords[:, 0], metro_coords[:, 1])
        dist_metro[i] = metro_dists.min()

        # Nearest IT park
        it_dists = haversine_vectorized(lat, lon, it_coords[:, 0], it_coords[:, 1])
        dist_it[i] = it_dists.min()

        # Fixed-point distances
        dist_center[i]  = haversine_km(lat, lon, *MG_ROAD_COORDS)
        dist_airport[i] = haversine_km(lat, lon, *AIRPORT_COORDS)
        dist_orr[i]     = haversine_km(lat, lon, *ORR_REF_COORDS)

    df["dist_metro_km"]             = np.round(dist_metro, 3)
    df["dist_nearest_it_park_km"]   = np.round(dist_it, 3)
    df["dist_city_center_km"]       = np.round(dist_center, 3)
    df["dist_airport_km"]           = np.round(dist_airport, 3)
    df["dist_orr_km"]               = np.round(dist_orr, 3)

    print(f"  Computed in {time.time() - t_dist:.1f}s")
    for col in ["dist_metro_km", "dist_nearest_it_park_km", "dist_city_center_km",
                "dist_airport_km", "dist_orr_km"]:
        print(f"  {col:30s}: min={df[col].min():.2f} km, "
              f"max={df[col].max():.2f} km, mean={df[col].mean():.2f} km")

    # ══════════════════════════════════════════════════════════════════════════
    # ISSUE 3: Fix double encoding — drop ALL OHE dummy columns
    # ══════════════════════════════════════════════════════════════════════════
    OHE_PREFIXES = [
        "property_type_", "furnishing_", "facing_", "ownership_type_",
        "availability_", "listing_by_", "listing_type_", "locality_tier_",
        "age_category_", "flooring_type_",
    ]

    ohe_cols = [
        c for c in df.columns
        if any(c.startswith(p) for p in OHE_PREFIXES)
        and "_encoded" not in c
    ]

    df = df.drop(columns=ohe_cols)
    log_step(5, "Drop OHE dummy columns (keep label-encoded only)", len(df),
             extra=f"Dropped {len(ohe_cols)} OHE columns:\n  " +
                   "\n  ".join(ohe_cols))

    # ══════════════════════════════════════════════════════════════════════════
    # ISSUE 4: Drop leaky features (used to compute ROI)
    # ══════════════════════════════════════════════════════════════════════════
    LEAKY_COLS = [
        "monthly_rent",           # numerator of ROI formula
        "asking_price",           # denominator of ROI formula
        "price_per_sqft",         # = asking_price / total_sqft
        "log_monthly_rent",       # log of leaky col
        "log_asking_price",       # log of leaky col
        "log_price_per_sqft",     # log of leaky col
    ]

    actual_leaky = [c for c in LEAKY_COLS if c in df.columns]
    df = df.drop(columns=actual_leaky)
    log_step(6, "Drop leaky features (ROI formula inputs)", len(df),
             extra=f"Dropped {len(actual_leaky)} columns: {actual_leaky}")

    # ══════════════════════════════════════════════════════════════════════════
    # ISSUE 7: Drop redundant log columns
    # ══════════════════════════════════════════════════════════════════════════
    log_cols = [c for c in df.columns if c.startswith("log_")]
    if log_cols:
        df = df.drop(columns=log_cols)
        log_step(7, "Drop redundant log columns", len(df),
                 extra=f"Dropped: {log_cols}")
    else:
        log_step(7, "Drop redundant log columns", len(df),
                 extra="No log columns remaining (already dropped as leaky)")

    # ══════════════════════════════════════════════════════════════════════════
    # ISSUE 8: Drop source_encoded (scraping metadata, not a property feature)
    # ══════════════════════════════════════════════════════════════════════════
    if "source_encoded" in df.columns:
        df = df.drop(columns=["source_encoded"])
        log_step(8, "Drop source_encoded (metadata, not predictive)", len(df))

    # ══════════════════════════════════════════════════════════════════════════
    # Final column ordering & validation
    # ══════════════════════════════════════════════════════════════════════════
    TARGET = "roi_annual_pct"

    # Group columns logically
    structural = [
        "bhk", "bathrooms", "balconies", "total_sqft", "carpet_sqft",
        "floor_no", "total_floors", "floor_fraction",
        "property_age_yrs", "parking_count", "rera_registered",
    ]

    amenity = [c for c in df.columns if c.startswith("has_")] + ["amenity_score"]

    location = [
        "latitude", "longitude",
        "dist_metro_km", "dist_nearest_it_park_km", "dist_city_center_km",
        "dist_airport_km", "dist_orr_km",
    ]

    encoded = [c for c in df.columns if c.endswith("_encoded")]

    target = [TARGET]

    # Collect and order
    ordered_cols = structural + amenity + location + encoded + target
    # Catch any columns not yet categorized
    remaining = [c for c in df.columns if c not in ordered_cols]
    if remaining:
        print(f"\n  ⚠ Uncategorized columns (included at end): {remaining}")
        ordered_cols += remaining

    df = df[ordered_cols]

    # ── Final validation ────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  FINAL VALIDATION")
    print(f"{'='*60}")
    print(f"  Shape           : {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(f"  Total nulls     : {df.isnull().sum().sum()}")
    print(f"  Duplicate rows  : {df.duplicated().sum()}")
    print(f"  Target column   : {TARGET}")
    print(f"  Target range    : {df[TARGET].min():.4f}% – {df[TARGET].max():.4f}%")
    print(f"  Target mean     : {df[TARGET].mean():.4f}%")
    print(f"  Feature count   : {df.shape[1] - 1}")
    print(f"\n  Columns ({df.shape[1]}):")
    for i, c in enumerate(df.columns):
        dtype = df[c].dtype
        nunique = df[c].nunique()
        if c == TARGET:
            print(f"  {i:3d}: {c:35s} [{dtype}]  ← TARGET")
        else:
            print(f"  {i:3d}: {c:35s} [{dtype}]  unique={nunique}")

    # ── Sanity checks ───────────────────────────────────────────────────────
    errors = []

    if df.isnull().sum().sum() > 0:
        errors.append("Dataset still has null values!")
    if TARGET not in df.columns:
        errors.append("Target column missing!")
    if "monthly_rent" in df.columns or "asking_price" in df.columns:
        errors.append("Leaky features still present!")
    if any(c for c in df.columns if c.startswith("log_")):
        errors.append("Log columns still present!")
    if "source_encoded" in df.columns:
        errors.append("source_encoded still present!")
    # Check no OHE dummies remain
    ohe_remaining = [c for c in df.columns
                     if any(c.startswith(p) for p in OHE_PREFIXES)
                     and "_encoded" not in c]
    if ohe_remaining:
        errors.append(f"OHE dummy columns still present: {ohe_remaining}")

    if errors:
        print(f"\n  🔴 VALIDATION FAILED:")
        for e in errors:
            print(f"     • {e}")
        sys.exit(1)
    else:
        print(f"\n  ✅ ALL VALIDATION CHECKS PASSED")

    # ── Save ────────────────────────────────────────────────────────────────
    df.to_csv(OUTPUT_CSV, index=False)
    file_size_mb = os.path.getsize(OUTPUT_CSV) / (1024 * 1024)
    print(f"\n  💾 Saved: {OUTPUT_CSV}")
    print(f"     Size : {file_size_mb:.1f} MB")
    print(f"     Rows : {len(df):,}")
    print(f"     Cols : {df.shape[1]}")

    # ── Summary ─────────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  PIPELINE COMPLETE ({time.time() - t0:.1f}s)")
    print(f"{'='*60}")
    print(f"  Input:  {initial_rows:,} rows × {initial_cols} cols")
    print(f"  Output: {len(df):,} rows × {df.shape[1]} cols")
    print(f"  Rows removed: {initial_rows - len(df):,} "
          f"({(initial_rows - len(df)) / initial_rows * 100:.1f}%)")
    print(f"\n  Issues resolved:")
    print(f"    ✅ Issue 1: roi_annual_pct computed (target)")
    print(f"    ✅ Issue 2: Corrupt price/rent rows filtered")
    print(f"    ✅ Issue 3: Double encoding fixed (OHE dropped)")
    print(f"    ✅ Issue 4: Leaky features dropped")
    print(f"    ✅ Issue 5: 5 distance features computed from lat/lon")
    print(f"    ✅ Issue 6: amenity_score computed")
    print(f"    ✅ Issue 7: Log duplicate columns dropped")
    print(f"    ✅ Issue 8: source_encoded dropped")
    print(f"\n  Ready for model training! 🚀")
    print(f"  Next: python 06_model_training/02_train_models.py")


if __name__ == "__main__":
    main()
