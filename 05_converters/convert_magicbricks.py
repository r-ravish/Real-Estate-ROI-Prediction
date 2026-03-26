"""
05_converters/convert_magicbricks.py
======================================
Converts raw/scraped_magicbricks.csv -> converted/magicbricks_flat.csv

Reads the raw scraper output and maps every row through parser_utils.convert_row()
to produce a flat CSV with the canonical target columns.

No cleaning. No normalization. Raw strings only.

Usage
-----
    python3 05_converters/convert_magicbricks.py

Input  : raw/scraped_magicbricks.csv
Output : converted/magicbricks_flat.csv
"""

import os
import sys
import logging

import pandas as pd

# Allow import from 05_converters/ (where parser_utils.py lives)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from parser_utils import convert_row, TARGET_COLUMNS   # noqa

INPUT_FILE  = "raw/scraped_magicbricks.csv"
OUTPUT_DIR  = "converted"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "magicbricks_flat.csv")
LOG_FILE    = "logs/convert_magicbricks.log"

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler(LOG_FILE), logging.StreamHandler()],
)
log = logging.getLogger("convert_magicbricks")


def run():
    if not os.path.exists(INPUT_FILE):
        log.error(f"Input file not found: {INPUT_FILE}")
        log.error("Run raw/combine_magicbricks.py first.")
        return

    log.info(f"Loading: {INPUT_FILE}")
    df_raw = pd.read_csv(INPUT_FILE, dtype=str, keep_default_na=False, low_memory=False)
    log.info(f"  Loaded {len(df_raw)} rows x {len(df_raw.columns)} columns")

    # Drop index/search pages — keep only actual property detail rows
    before = len(df_raw)
    df_raw = df_raw[df_raw["listing_url"].str.contains("propertyDetails", na=False)]
    log.info(f"  Dropped {before - len(df_raw)} non-property rows → {len(df_raw)} listings remain")

    converted_rows = []
    for idx, row in df_raw.iterrows():
        row_dict = row.to_dict()
        try:
            flat = convert_row(row_dict)
        except Exception as e:
            log.warning(f"  Row {idx} conversion error: {e}")
            flat = {col: None for col in TARGET_COLUMNS}
            flat["source"]      = "magicbricks"
            flat["listing_url"] = row_dict.get("listing_url")
            flat["fetch_error"] = f"conversion_error: {e}"
        converted_rows.append(flat)

        if (idx + 1) % 500 == 0:
            log.info(f"  Processed {idx + 1}/{len(df_raw)} rows ...")

    df_out = pd.DataFrame(converted_rows)

    # Ensure all target columns exist (fill missing with empty string, not NaN)
    for col in TARGET_COLUMNS:
        if col not in df_out.columns:
            df_out[col] = ""

    df_out = df_out[TARGET_COLUMNS]

    # Collapse newlines inside raw_jsonld so every row stays on a single CSV line
    if "raw_jsonld" in df_out.columns:
        df_out["raw_jsonld"] = (
            df_out["raw_jsonld"]
            .astype(str)
            .str.replace(r"[\r\n]+", " ", regex=True)
            .str.strip()
        )

    df_out.to_csv(OUTPUT_FILE, index=False)
    log.info(f"Saved {len(df_out)} rows -> {OUTPUT_FILE}")

    # Quick fill-rate report
    print(f"\n[MagicBricks] Converted: {len(df_out)} rows")
    print(f"Column fill rates (non-empty):")
    for col in TARGET_COLUMNS:
        filled = (df_out[col].astype(str).str.strip().replace("None", "").replace("nan", "") != "").sum()
        pct = filled / len(df_out) * 100 if len(df_out) else 0
        if pct > 0:
            print(f"  {col:<35} {filled:>6} ({pct:5.1f}%)")


if __name__ == "__main__":
    run()