# 🏡 Bangalore Real Estate ROI Predictor

A complete, end-to-end data engineering pipeline to scrape, parse, standardize, and clean real estate properties in Bangalore. The ultimate goal is to predict **Return on Investment (ROI)** for purchasing vs. renting, using an XGBoost Regression model.

This project handles the complete journey from raw, messy HTML/JSON scrapes to a fully imputed, zero-NaN, machine-learning-ready CSV file.

## 🌟 Project Overview
1. **Scraping**: Extracting real-world property listings from top Indian real estate platforms (MagicBricks, Housing, SquareYards, CommonFloor, Nobroker, 99acres).
2. **Kaggle & Synthetic Data**: Merging additional high-quality Kaggle datasets and generating synthetic data to balance the distributions.
3. **Standardization Pipeline**: Converting all raw scrapings into a unified 75-column feature schema.
4. **Data Cleaning Notebook**: A robust Jupyter notebook (`Data_Cleaning_RealEstate.ipynb`) that fills every missing value logic-based imputation and outputs an XGBoost-ready dataset.

## 📂 Repository Structure

The project is structured sequentially, reflecting the data flow:

```
├── 01_scrapers/          # Scripts to scrape major property portals
├── 02_kaggle/            # Scripts to sample and ingest Kaggle real-estate datasets
├── 03_synthetic/         # Generating synthetic data to balance property types
├── 04_merge/             # Merging all standardized CSVs into one primary scraped_dataset.csv
├── 05_converters/        # Portal-specific parsers to normalize raw scraped HTML/JSON arrays
├── 05_feature_schema.py  # A canonical data schema rulebook mapping all features
├── final/
│   ├── scraped_dataset.csv   # The raw merged output of all pipelines (starting point)
│   └── cleaned_dataset.csv   # The final clean output of the Jupyter notebook
└── Data_Cleaning_RealEstate.ipynb # The final cleaning, imputation, and encoding engine
```

## 📊 The Dataset

The pipeline standardizes the data into roughly 75 columns across five major categories:

* **Structural:** `bhk`, `bathrooms`, `balconies`, `total_sqft`, `carpet_sqft`, `total_floors`, `property_age_yrs`, `facing`, `furnishing`.
* **Financial (The Core):** `asking_price` (Sale price), `monthly_rent`, `price_per_sqft`. (Real-world numbers are intentionally unscaled to maintain interpretability). Logarithmic transformed columns are also provided (`log_asking_price`).
* **Location:** `latitude`, `longitude`, `locality`, `city`. (Mapped to established Tier systems like "Prime", "Emerging").
* **Amenities (Binary):** Derived smartly from text descriptions mapping to 15+ boolean features (e.g., `has_pool`, `has_gym`, `has_security`, `has_power_backup`).
* **Market:** `listing_type` (sale vs rent), `property_type`, `availability`.

### Cleaning & Preprocessing Workflow

The `Data_Cleaning_RealEstate.ipynb` acts as the final brain of the pipeline before modeling. It runs the following complex operations:
1. **Intelligent Amenity Generation:** Instead of leaving missing amenities as `0`, it parses raw descriptions utilizing regex to detect hidden features (e.g., "swimming pool", "24x7 security").
2. **Standardization:** Re-mapping dirty strings (e.g., "Semi Furnished", "Semi-Furnished") into clean categories.
3. **Smart Missing Value Imputation (Zero NaNs):** Features like `balconies` or `bathrooms` are computed based on median values grouped by `bhk` and `property_type`, rather than blindly assigning table medians.
4. **Outlier Clipping:** Dropping logical impossibilities (e.g., prices that equate to 10 rupees per sqft, or 8+ BHK apartments).
5. **Categorical Encoding:** Applying `LabelEncoder` for dense tree-based model features, and **One-Hot Encoding** (`pd.get_dummies()`) for low-cardinality flags (e.g., `listing_type_sale`).
6. **Preservation of Numeric Values:** To maintain realistic analysis (e.g., actual Square Footage or Rupee value), continuous numeric columns are kept in their original scale rather than applying 0-1 MinMax constraints. Log transforms (`log_asking_price`) provide normalized versions for linear models.

## 🚀 How to Run the Pipeline

1. **Scrape raw data:** Navigate to `01_scrapers/` and execute the desired websites' scripts. Raw files go to `/raw`.
2. **Convert formats:** Run the converter scripts in `05_converters/` to map the source-specific anomalies to `05_feature_schema.py`. Output goes to `/converted`.
3. **Merge data:** Execute `04_merge/merge_pipeline.py` to combine everything into `final/scraped_dataset.csv`.
4. **Clean data :** Run `Data_Cleaning_RealEstate.ipynb` sequentially.
5. **Model Ready!** Grab `final/cleaned_dataset.csv` and begin feeding it into your XGBoost or Random Forest model!

---

*This dataset structure provides a perfectly clean, richly featured state space for machine learning algorithms to map the intricacies of the Bangalore housing market.*
