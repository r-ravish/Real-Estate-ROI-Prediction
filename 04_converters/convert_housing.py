"""
05_converters/convert_housing.py
==================================
Converts raw/scraped_housing.csv -> converted/housing_flat.csv

Usage: python3 05_converters/convert_housing.py
"""

import os, sys, logging
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from parser_utils import convert_row, TARGET_COLUMNS

INPUT_FILE  = "raw/scraped_housing.csv"
OUTPUT_DIR  = "converted"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "housing_flat.csv")
LOG_FILE    = "logs/convert_housing.log"

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler(LOG_FILE), logging.StreamHandler()],
)
log = logging.getLogger("convert_housing")


def run():
    if not os.path.exists(INPUT_FILE):
        log.error(f"Input file not found: {INPUT_FILE}")
        log.error("Run 01_scrapers/housing_scraper.py first.")
        return

    log.info(f"Loading: {INPUT_FILE}")
    df_raw = pd.read_csv(INPUT_FILE, dtype=str, keep_default_na=False, low_memory=False)
    log.info(f"  Loaded {len(df_raw)} rows x {len(df_raw.columns)} columns")

    converted_rows = []
    for idx, row in df_raw.iterrows():
        row_dict = row.to_dict()
        try:
            flat = convert_row(row_dict)
            
            # --- HOUSING.COM URL FALLBACKS ---
            url_str = str(flat.get("listing_url", "") or "").lower()
            
            # 1. Fallback BHK
            if not flat.get("bhk_raw"):
                import re
                bhk_match = re.search(r'(\d+)-bhk', url_str)
                if bhk_match:
                    flat["bhk_raw"] = bhk_match.group(1) + " BHK"
            
            # 2. Fallback Area
            if not flat.get("area_raw"):
                area_match = re.search(r'(\d+)-sqft', url_str)
                if area_match:
                    flat["area_raw"] = area_match.group(1) + " sqft"
                    
            # 3. Fallback Property Type
            if not flat.get("property_type_raw"):
                if "independent-house" in url_str: flat["property_type_raw"] = "Independent House"
                elif "apartment" in url_str or "flat" in url_str: flat["property_type_raw"] = "Apartment"
                elif "villa" in url_str: flat["property_type_raw"] = "Villa"
                elif "independent-floor" in url_str: flat["property_type_raw"] = "Builder Floor"
                
            # 4. Fallback Locality 
            if not flat.get("locality_raw") and "-in-" in url_str:
                loc_match = re.search(r'-in-([a-z0-9-]+)-bengaluru', url_str)
                if loc_match:
                    flat["locality_raw"] = loc_match.group(1).replace("-", " ").title()

        except Exception as e:
            log.warning(f"  Row {idx} conversion error: {e}")
            flat = {col: None for col in TARGET_COLUMNS}
            flat["source"]      = "housing"
            flat["listing_url"] = row_dict.get("listing_url")
            flat["fetch_error"] = f"conversion_error: {e}"
        converted_rows.append(flat)

        if (idx + 1) % 500 == 0:
            log.info(f"  Processed {idx + 1}/{len(df_raw)} rows ...")

    df_out = pd.DataFrame(converted_rows)

    for col in TARGET_COLUMNS:
        if col not in df_out.columns:
            df_out[col] = ""

    df_out = df_out[TARGET_COLUMNS]

    for blob_col in ["raw_jsonld", "raw_description", "raw_tables_dump"]:
        if blob_col in df_out.columns:
            df_out[blob_col] = (
                df_out[blob_col].astype(str)
                .str.replace(r"[\r\n]+", " ", regex=True).str.strip()
            )

    df_out.to_csv(OUTPUT_FILE, index=False)
    log.info(f"Saved {len(df_out)} rows -> {OUTPUT_FILE}")

    print(f"\n[Housing] Converted: {len(df_out)} rows")
    print(f"Column fill rates (non-empty):")
    for col in TARGET_COLUMNS:
        filled = (df_out[col].astype(str).str.strip().replace("None", "").replace("nan", "") != "").sum()
        pct = filled / len(df_out) * 100 if len(df_out) else 0
        if pct > 0:
            print(f"  {col:<35} {filled:>6} ({pct:5.1f}%)")


if __name__ == "__main__":
    run()
