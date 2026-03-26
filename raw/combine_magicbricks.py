"""
raw/combine_magicbricks.py
==========================
Combines _chk_mb_rent.csv and _chk_mb_sale.csv into a single
scraped_magicbricks.csv in the raw/ folder.

No cleaning. No filtering. Raw concat only.

Usage
-----
    python3 raw/combine_magicbricks.py
"""

import os
import pandas as pd

RAW_DIR   = os.path.dirname(os.path.abspath(__file__))
FILE_RENT = os.path.join(RAW_DIR, "_chk_mb_rent.csv")
FILE_SALE = os.path.join(RAW_DIR, "_chk_mb_sale.csv")
OUTPUT    = os.path.join(RAW_DIR, "scraped_magicbricks.csv")

df_rent = pd.read_csv(FILE_RENT, dtype=str, keep_default_na=False, low_memory=False)
df_sale = pd.read_csv(FILE_SALE, dtype=str, keep_default_na=False, low_memory=False)

print(f"Rent rows : {len(df_rent)}")
print(f"Sale rows : {len(df_sale)}")

df_combined = pd.concat([df_rent, df_sale], ignore_index=True)
df_combined.to_csv(OUTPUT, index=False)

print(f"Combined  : {len(df_combined)} rows -> {OUTPUT}")
