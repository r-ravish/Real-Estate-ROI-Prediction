"""
02_kaggle/kaggle_downloader.py
================================
Downloads Bangalore real-estate datasets from Kaggle.
Loads them with ZERO cleaning — columns kept as-is, values as-is.

The point is to preserve the original messiness of each dataset:
  - Mixed price formats across datasets
  - Different column names for the same thing
  - Kaggle's 'size' column says "2 BHK" — we keep it as "2 BHK"
  - Price might be in Lakhs, Crores, raw rupees, or strings — we don't touch it
  - Some datasets have 'location', others have 'locality', others 'neighbourhood'
  - Missing values stay missing
  - Outliers stay in

The merge pipeline (04_merge/) will stack all raw CSVs and add a 'source' column.
The preprocessing notebook (next phase) handles all the cleanup.

Setup
-----
    pip install kaggle
    Place kaggle.json in ~/.kaggle/
    chmod 600 ~/.kaggle/kaggle.json

Usage
-----
    python kaggle_downloader.py

Output
------
    converted/kaggle_combined.csv   ← all datasets stacked raw, zero cleaning (sampled to 2500 rows)
"""

import os
import logging
import subprocess

import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler("logs/kaggle.log"), logging.StreamHandler()],
)
log = logging.getLogger("kaggle")

os.makedirs("raw", exist_ok=True)
os.makedirs("logs", exist_ok=True)
KAGGLE_DIR = "raw/kaggle_downloads"
os.makedirs(KAGGLE_DIR, exist_ok=True)


# ── Kaggle CLI download ───────────────────────────────────────────────────────
def kaggle_download(dataset_slug: str, out_dir: str) -> bool:
    cmd = [
        "kaggle", "datasets", "download",
        "-d", dataset_slug,
        "-p", out_dir,
        "--unzip"
    ]
    log.info(f"Downloading: {dataset_slug}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        log.error(f"  FAILED: {result.stderr.strip()}")
        return False
    log.info(f"  OK → {out_dir}")
    return True


def find_csvs(directory: str) -> list:
    csvs = []
    for root, _, files in os.walk(directory):
        for f in files:
            if f.lower().endswith(".csv"):
                csvs.append(os.path.join(root, f))
    return sorted(csvs)


# ── Load a CSV completely raw ─────────────────────────────────────────────────
def load_raw_csv(csv_path: str, source_tag: str) -> pd.DataFrame:
    """
    Load CSV with everything as string dtype.
    This preserves the original messiness exactly:
      - "₹45 L" stays "₹45 L"  (not parsed to float)
      - "2 BHK" stays "2 BHK"  (not parsed to int)
      - "1200 - 1500" stays "1200 - 1500"
      - "" stays ""  (not coerced to NaN yet)
      - "None" stays "None"  (not coerced to Python None)
    """
    log.info(f"  Loading raw: {csv_path}")
    try:
        df = pd.read_csv(
            csv_path,
            dtype=str,           # everything as string
            keep_default_na=False,  # don't auto-convert "" or "NA" to NaN
            low_memory=False,
        )
        df["source"]       = f"kaggle_{source_tag}"
        df["kaggle_file"]  = os.path.basename(csv_path)
        df["scraped_at"]   = pd.Timestamp.utcnow().isoformat()
        log.info(f"    {len(df)} rows × {len(df.columns)} cols")
        return df
    except Exception as e:
        log.error(f"  Failed to load {csv_path}: {e}")
        return pd.DataFrame()


# ── Dataset registry ──────────────────────────────────────────────────────────
# (slug, local_subdir, source_tag)
DATASETS = [
    # Classic Bangalore housing dataset — has location, size, total_sqft, bath, balcony, price (Lakhs)
    (
        "amitabhajoy/bengaluru-house-price-data",
        "bengaluru_house_data",
        "bengaluru_house_data",
    ),
]


# ── Entry point ───────────────────────────────────────────────────────────────
def run():
    all_dfs = []

    for slug, subdir, source_tag in DATASETS:
        dl_dir = os.path.join(KAGGLE_DIR, subdir)
        os.makedirs(dl_dir, exist_ok=True)

        success = kaggle_download(slug, dl_dir)
        if not success:
            log.warning(f"Skipping {slug}")
            continue

        csvs = find_csvs(dl_dir)
        if not csvs:
            log.warning(f"No CSVs found in {dl_dir}")
            continue

        for csv_path in csvs:
            df = load_raw_csv(csv_path, source_tag)
            if not df.empty:
                all_dfs.append(df)

    if not all_dfs:
        log.error("No Kaggle data loaded. Check kaggle.json setup.")
        return

    # Stack all raw dataframes — columns will NOT align perfectly.
    # That's expected and correct — different datasets have different columns.
    # pd.concat fills missing columns with NaN.
    combined = pd.concat(all_dfs, ignore_index=True, sort=False)
    
    # Downsample to exactly 2500 rows as requested
    if len(combined) > 2500:
        combined = combined.sample(n=2500, random_state=42).reset_index(drop=True)
        log.info(f"Downsampled combined Kaggle dataset to {len(combined)} rows.")

    log.info(f"\nKaggle combined: {len(combined)} rows × {len(combined.columns)} columns")
    log.info(f"Sources: {combined['source'].value_counts().to_dict()}")
    log.info(f"Columns (messy, unaligned): {combined.columns.tolist()}")

    out_path = "converted/kaggle_combined.csv"
    combined.to_csv(out_path, index=False)
    log.info(f"Raw combined saved → {out_path}")

    # Print sample of the raw messiness
    print(f"\nShape: {combined.shape}")
    print(f"\nColumn count per source (shows how unaligned they are):")
    for src in combined["source"].unique():
        sub = combined[combined["source"] == src]
        non_null_cols = sub.columns[sub.notna().any()].tolist()
        print(f"  {src}: {len(non_null_cols)} populated cols, {len(sub)} rows")

    print(f"\nAll unique column names across datasets ({len(combined.columns)}):")
    print(combined.columns.tolist())

    print(f"\nSample of raw price values (messy as expected):")
    for price_col in [c for c in combined.columns
                      if "price" in c.lower() or "cost" in c.lower() or "rent" in c.lower()]:
        sample = combined[price_col].dropna().head(5).tolist()
        print(f"  [{price_col}]: {sample}")

    return combined


if __name__ == "__main__":
    run()