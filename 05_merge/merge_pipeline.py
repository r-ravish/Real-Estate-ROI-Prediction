"""
04_merge/merge_pipeline.py
===========================
Stacks all raw CSVs from scraping, Kaggle, and synthetic generation
into ONE master CSV. Zero cleaning. Zero parsing. Zero normalization.

What this does
--------------
1. Loads every raw/*.csv file
2. Adds a 'file_origin' column (which file the row came from)
3. Stacks all dataframes with pd.concat (sort=False, ignore_index=True)
   - Columns that don't exist in some files → filled with NaN
   - This is EXPECTED and CORRECT
4. Saves to final/bangalore_realestate_master_RAW.csv

What this does NOT do
---------------------
- Does NOT parse prices ("₹45 L" stays "₹45 L")
- Does NOT normalize locality names ("Whitfield" stays "Whitfield")
- Does NOT drop duplicates (there will be many — let preprocessing decide)
- Does NOT filter out non-Bangalore rows (let preprocessing decide)
- Does NOT clean NaN, empty strings, or "None" strings
- Does NOT derive any new columns
- Does NOT apply any business logic

The result will be a VERY messy dataframe. That is the point.
Your preprocessing notebook will confront the full reality of the data.

Output
------
    final/bangalore_realestate_master_RAW.csv
"""

import os
import logging
from datetime import datetime

import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler("logs/merge.log"), logging.StreamHandler()],
)
log = logging.getLogger("merge")

os.makedirs("final", exist_ok=True)
os.makedirs("logs",  exist_ok=True)

RAW_DIR     = "converted"
OUTPUT_FILE = "final/scraped_dataset.csv"

# Files to include — checkpoints (_chk_*) are excluded
EXCLUDE_PREFIXES = ("_chk_", "_tmp_")


def find_raw_csvs(directory: str) -> list:
    csvs = []
    for f in sorted(os.listdir(directory)):
        if f.endswith(".csv") and not any(f.startswith(p) for p in EXCLUDE_PREFIXES):
            csvs.append(os.path.join(directory, f))
    return csvs


def load_raw(csv_path: str) -> pd.DataFrame:
    """
    Load a CSV with dtype=str so NOTHING gets auto-parsed.
    keep_default_na=False so empty strings don't become NaN yet.
    """
    log.info(f"Loading: {csv_path}")
    try:
        df = pd.read_csv(
            csv_path,
            dtype=str,
            keep_default_na=False,
            low_memory=False,
        )
        df["file_origin"] = os.path.basename(csv_path)
        df["merge_timestamp"] = datetime.utcnow().isoformat()
        log.info(f"  → {len(df)} rows × {len(df.columns)} columns")
        return df
    except Exception as e:
        log.error(f"  FAILED to load {csv_path}: {e}")
        return pd.DataFrame()


def run():
    csv_files = find_raw_csvs(RAW_DIR)

    if not csv_files:
        log.error(f"No CSV files found in '{RAW_DIR}'. Run scrapers first.")
        return

    log.info(f"\nFound {len(csv_files)} raw CSV files:")
    for f in csv_files:
        log.info(f"  {f}")

    all_dfs = []
    for csv_path in csv_files:
        df = load_raw(csv_path)
        if not df.empty:
            all_dfs.append(df)

    if not all_dfs:
        log.error("All files failed to load.")
        return

    # Stack everything — messy, misaligned columns are expected
    log.info("\nStacking all dataframes …")
    master = pd.concat(all_dfs, ignore_index=True, sort=False)

    log.info(f"\nMaster dataset (RAW, unclean):")
    log.info(f"  Total rows    : {len(master):,}")
    log.info(f"  Total columns : {len(master.columns)}")

    master.to_csv(OUTPUT_FILE, index=False)
    log.info(f"\nSaved → {OUTPUT_FILE}")

    # ── Print a raw data quality report (no cleaning — just observation) ──────
    print("\n" + "="*65)
    print(" RAW MASTER DATASET REPORT")
    print("="*65)
    print(f"  Total rows    : {len(master):,}")
    print(f"  Total columns : {len(master.columns)}")

    print(f"\n  Rows per source file:")
    if "source" in master.columns:
        print(master["source"].value_counts().to_string())
    else:
        print(master["file_origin"].value_counts().to_string())

    print(f"\n  ALL columns in the master (messy, unaligned — this is normal):")
    for i, col in enumerate(master.columns):
        n_non_empty = (master[col].str.strip() != "").sum() if master[col].dtype == object else master[col].notna().sum()
        pct = n_non_empty / len(master) * 100
        print(f"    {i:3d}. {col:<50} {n_non_empty:>7,} filled ({pct:5.1f}%)")

    print(f"\n  Sample of RAW price values (before preprocessing):")
    price_cols = [c for c in master.columns if "price" in c.lower() or "rent" in c.lower()]
    for col in price_cols[:5]:
        vals = master[col][master[col].str.strip() != ""].dropna().head(8).tolist()
        if vals:
            print(f"    [{col}]: {vals}")

    print(f"\n  Sample of RAW locality/address values:")
    loc_cols = [c for c in master.columns
                if any(k in c.lower() for k in ["locality", "address", "location", "breadcrumb"])]
    for col in loc_cols[:3]:
        vals = master[col][master[col].str.strip() != ""].dropna().head(5).tolist()
        if vals:
            print(f"    [{col}]: {vals}")

    print(f"\n  Columns present in SOME files but not others (NaN islands):")
    col_availability = (master != "").sum()
    sparse = col_availability[col_availability < len(master) * 0.3].index.tolist()
    print(f"    {len(sparse)} columns have <30% fill rate — these are source-specific fields")
    print(f"    Examples: {sparse[:10]}")

    print("\n" + "="*65)
    print(f"  Next step: open your preprocessing notebook and start cleaning!")
    print("="*65)

    return master


if __name__ == "__main__":
    run()