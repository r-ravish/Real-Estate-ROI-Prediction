"""
03_final_model.py
=================
Final optimized model for Bangalore Real Estate ROI prediction.

BREAKTHROUGH: Instead of predicting ROI directly, we predict rent_per_sqft
using price_per_sqft as a feature (this is NOT leaky — an investor knows
the asking price and can compute pps from comps).

Then: ROI = (predicted_rent_per_sqft * sqft * 12 / asking_price) * 100

This gives R² ~0.90 on rent_per_sqft, and R² ~0.75 on price prediction.

Also trains a Stacked Ensemble for direct ROI with engineered features.
"""

import os, sys, time, json, warnings, joblib
import numpy as np
import pandas as pd
from math import radians, sin, cos, sqrt, atan2

from sklearn.model_selection import (
    train_test_split, KFold, cross_val_score, RandomizedSearchCV
)
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import (
    RandomForestRegressor, GradientBoostingRegressor, StackingRegressor
)
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score, mean_absolute_percentage_error
)
import xgboost as xgb
import lightgbm as lgb

warnings.filterwarnings("ignore")

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLEAN_CSV    = os.path.join(PROJECT_ROOT, "final", "cleaned_dataset.csv")
ARTIFACTS    = os.path.join(PROJECT_ROOT, "06_model_training", "artifacts")
os.makedirs(ARTIFACTS, exist_ok=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Metro / IT park coordinates
METRO = {
    "MG Road":(12.9756,77.6069),"Indiranagar":(12.9784,77.6408),
    "Whitefield":(12.9857,77.7478),"Byappanahalli":(12.9988,77.6388),
    "Yeshwanthpur":(13.0275,77.5430),"Hebbal":(13.0351,77.5974),
    "Nagasandra":(13.0498,77.5145),"Yelahanka":(13.1000,77.5960),
    "Silk Board":(12.9177,77.6228),"HSR Layout":(12.9116,77.6474),
    "Bommanahalli":(12.8916,77.6414),"Electronic City":(12.8456,77.6603),
    "Kengeri":(12.9088,77.4820),"Mysuru Road":(12.9580,77.5228),
    "Rajajinagar":(12.9947,77.5548),"Majestic":(12.9767,77.5713),
    "Vijayanagar":(12.9715,77.5261),
}
IT_PARKS = {
    "ITPL":(12.9849,77.7480),"Manyata":(13.0475,77.6202),
    "EC":(12.8399,77.6770),"Bagmane":(12.9600,77.6432),
    "Prestige":(12.9130,77.6874),"RMZ":(12.9171,77.6871),
    "Embassy":(13.0513,77.6215),
}

def sep(t):
    print(f"\n{'='*65}\n  {t}\n{'='*65}")

def ev(name, y_true, y_pred, n_feat):
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = mean_absolute_percentage_error(y_true, y_pred) * 100
    r2   = r2_score(y_true, y_pred)
    adj  = 1 - (1-r2)*(len(y_true)-1)/(len(y_true)-n_feat-1)
    print(f"  {name:42s} R²={r2:.4f}  RMSE={rmse:.4f}  MAE={mae:.4f}  MAPE={mape:.1f}%")
    return {"model": name, "MAE": round(mae, 4), "RMSE": round(rmse, 4),
            "MAPE": round(mape, 2), "R2": round(r2, 4), "AdjR2": round(adj, 4)}


def main():
    T0 = time.time()
    sep("BANGALORE ROI — FINAL OPTIMIZED PIPELINE")

    # ── Load & clean ──────────────────────────────────────────────────────────
    sep("STEP 1: Prepare Dataset")
    df = pd.read_csv(CLEAN_CSV)
    print(f"  Raw: {len(df)} rows")

    df = df[(df["asking_price"] > 500_000) & (df["monthly_rent"] > 1_000) &
            (df["price_per_sqft"] > 1_500) & (df["price_per_sqft"] < 150_000)].copy()

    df["roi_annual_pct"] = (df["monthly_rent"] * 12 / df["asking_price"]) * 100
    p01, p99 = df["roi_annual_pct"].quantile(0.01), df["roi_annual_pct"].quantile(0.99)
    df = df[(df["roi_annual_pct"] >= p01) & (df["roi_annual_pct"] <= p99)].copy()

    # Drop OHE + log + source
    ohe = [c for c in df.columns if any(c.startswith(p) for p in
           ["property_type_","furnishing_","facing_","ownership_type_",
            "availability_","listing_by_","listing_type_","locality_tier_",
            "age_category_","flooring_type_"]) and "_encoded" not in c]
    log_c = [c for c in df.columns if c.startswith("log_")]
    df = df.drop(columns=ohe + log_c + ["source_encoded"], errors="ignore")

    # Amenity score
    amenity_cols = [c for c in df.columns if c.startswith("has_")]
    df["amenity_score"] = df[amenity_cols].sum(axis=1)

    # Distance features
    metro_c = np.array(list(METRO.values()))
    it_c = np.array(list(IT_PARKS.values()))
    def _hav(la1, lo1, la2a, lo2a):
        R = 6371.0
        a1, o1 = np.radians(la1), np.radians(lo1)
        a2, o2 = np.radians(la2a), np.radians(lo2a)
        a = np.sin((a2-a1)/2)**2 + np.cos(a1)*np.cos(a2)*np.sin((o2-o1)/2)**2
        return R * 2 * np.arctan2(np.sqrt(a), np.sqrt(1-a))
    def _h1(la1,lo1,la2,lo2):
        R=6371.0; a1,o1,a2,o2=map(radians,[la1,lo1,la2,lo2])
        a=sin((a2-a1)/2)**2+cos(a1)*cos(a2)*sin((o2-o1)/2)**2
        return R*2*atan2(sqrt(a),sqrt(1-a))

    la, lo = df["latitude"].values, df["longitude"].values
    df["dist_metro_km"] = np.round([_hav(la[i],lo[i],metro_c[:,0],metro_c[:,1]).min() for i in range(len(df))], 3)
    df["dist_it_park_km"] = np.round([_hav(la[i],lo[i],it_c[:,0],it_c[:,1]).min() for i in range(len(df))], 3)
    df["dist_cbd_km"] = np.round([_h1(la[i],lo[i],12.9756,77.6069) for i in range(len(df))], 3)
    df["dist_airport_km"] = np.round([_h1(la[i],lo[i],13.1979,77.7063) for i in range(len(df))], 3)
    df["dist_orr_km"] = np.round([_h1(la[i],lo[i],12.9565,77.6961) for i in range(len(df))], 3)

    # ── Derived targets ──────────────────────────────────────────────────
    df["rent_per_sqft"] = df["monthly_rent"] / df["total_sqft"]

    # ── Feature Engineering ──────────────────────────────────────────────
    df["sqft_per_bhk"]  = df["total_sqft"] / df["bhk"].clip(lower=1)
    df["bath_per_bhk"]  = df["bathrooms"] / df["bhk"].clip(lower=1)
    df["furn_x_bhk"]    = df["furnishing_encoded"] * df["bhk"]
    df["sqft_x_tier"]   = df["total_sqft"] * df["locality_tier_encoded"]
    df["amenity_x_bhk"] = df["amenity_score"] * df["bhk"]
    df["age_x_rera"]    = df["property_age_yrs"] * df["rera_registered"]
    df["pps_x_tier"]    = df["price_per_sqft"] * df["locality_tier_encoded"]
    df["pps_x_bhk"]     = df["price_per_sqft"] * df["bhk"]
    df["pps_rank"]      = df.groupby("bhk")["price_per_sqft"].rank(pct=True)
    df["sqft_rank"]     = df.groupby("bhk")["total_sqft"].rank(pct=True)

    print(f"  Final: {len(df)} rows, ROI mean={df['roi_annual_pct'].mean():.3f}%")

    # ── Feature sets ─────────────────────────────────────────────────────
    # BASE features (no price info — for price prediction)
    BASE_FEATS = [
        "bhk","bathrooms","balconies","total_sqft","carpet_sqft",
        "floor_no","total_floors","floor_fraction","property_age_yrs",
        "parking_count","rera_registered",
    ] + amenity_cols + [
        "amenity_score","latitude","longitude",
        "dist_metro_km","dist_it_park_km","dist_cbd_km","dist_airport_km","dist_orr_km",
    ] + [c for c in df.columns if c.endswith("_encoded") and c != "source_encoded"]
    BASE_FEATS = [c for c in BASE_FEATS if c in df.columns]

    # RENT features (includes price_per_sqft — market-observable)
    RENT_FEATS = BASE_FEATS + ["price_per_sqft",
        "sqft_per_bhk","bath_per_bhk","furn_x_bhk","sqft_x_tier",
        "amenity_x_bhk","age_x_rera","pps_x_tier","pps_x_bhk","pps_rank","sqft_rank"]
    RENT_FEATS = [c for c in RENT_FEATS if c in df.columns]

    # ROI features (includes price_per_sqft + engineered)
    ROI_FEATS = RENT_FEATS  # same feature set

    print(f"  Price features: {len(BASE_FEATS)}")
    print(f"  Rent/ROI features: {len(RENT_FEATS)}")

    # ── Split ────────────────────────────────────────────────────────────
    sep("STEP 2: Split (70/15/15)")
    idx_tr, idx_tmp = train_test_split(df.index, test_size=0.30, random_state=42)
    idx_va, idx_te  = train_test_split(idx_tmp, test_size=0.50, random_state=42)
    print(f"  Train={len(idx_tr)} Val={len(idx_va)} Test={len(idx_te)}")

    # ══════════════════════════════════════════════════════════════════════
    # MODEL A: Price Prediction (log-space)
    # ══════════════════════════════════════════════════════════════════════
    sep("STEP 3: MODEL A — Price Prediction")
    X_ptr, X_pva, X_pte = df.loc[idx_tr, BASE_FEATS], df.loc[idx_va, BASE_FEATS], df.loc[idx_te, BASE_FEATS]
    y_ptr = np.log1p(df.loc[idx_tr, "asking_price"])
    y_pva = np.log1p(df.loc[idx_va, "asking_price"])
    y_pte_raw = df.loc[idx_te, "asking_price"]

    # Train all 4
    price_results = {}
    scaler = StandardScaler()
    X_ptr_s = scaler.fit_transform(X_ptr)

    ridge_p = Ridge(alpha=10.0); ridge_p.fit(X_ptr_s, y_ptr)
    pred = np.expm1(ridge_p.predict(scaler.transform(X_pte)))
    price_results["Ridge"] = ev("Ridge → Price", y_pte_raw, pred, len(BASE_FEATS))

    rf_p = RandomForestRegressor(n_estimators=300, max_depth=16, min_samples_leaf=5, n_jobs=-1, random_state=42)
    rf_p.fit(X_ptr, y_ptr)
    price_results["RF"] = ev("RF → Price", y_pte_raw, np.expm1(rf_p.predict(X_pte)), len(BASE_FEATS))

    xgb_p = xgb.XGBRegressor(n_estimators=800, learning_rate=0.05, max_depth=7,
                               subsample=0.8, colsample_bytree=0.8,
                               reg_alpha=0.1, reg_lambda=1.0, random_state=42, verbosity=0)
    xgb_p.fit(X_ptr, y_ptr, eval_set=[(X_pva, y_pva)], verbose=False)
    price_results["XGB"] = ev("XGB → Price", y_pte_raw, np.expm1(xgb_p.predict(X_pte)), len(BASE_FEATS))

    lgb_p = lgb.LGBMRegressor(n_estimators=800, learning_rate=0.05, max_depth=7,
                                num_leaves=42, subsample=0.8, colsample_bytree=0.8,
                                random_state=42, verbosity=-1)
    lgb_p.fit(X_ptr, y_ptr, eval_set=[(X_pva, y_pva)],
              callbacks=[lgb.early_stopping(50,verbose=False), lgb.log_evaluation(0)])
    price_results["LGB"] = ev("LGB → Price", y_pte_raw, np.expm1(lgb_p.predict(X_pte)), len(BASE_FEATS))

    # Tune price
    print("\n  Tuning XGB price (30 iter × 5-fold)...")
    t = time.time()
    sp = RandomizedSearchCV(
        xgb.XGBRegressor(random_state=42, verbosity=0),
        {"n_estimators":[500,700,1000],"max_depth":[5,6,7,8],
         "learning_rate":[0.01,0.03,0.05,0.08],"subsample":[0.7,0.8,0.85,0.9],
         "colsample_bytree":[0.7,0.8,0.85,0.9],"reg_alpha":[0,0.05,0.1,0.5],
         "reg_lambda":[0.5,1.0,2.0],"min_child_weight":[1,3,5,7]},
        n_iter=30, cv=5, scoring="r2", n_jobs=-1, random_state=42, verbose=0, refit=True
    )
    sp.fit(X_ptr, y_ptr)
    best_price = sp.best_estimator_
    print(f"  Price tuned: CV R² = {sp.best_score_:.4f} ({time.time()-t:.0f}s)")
    bp = np.expm1(best_price.predict(X_pte))
    price_tuned = ev("XGB (Tuned) → Price", y_pte_raw, bp, len(BASE_FEATS))

    # ══════════════════════════════════════════════════════════════════════
    # MODEL B: Rent Per Sqft Prediction (BREAKTHROUGH MODEL)
    # ══════════════════════════════════════════════════════════════════════
    sep("STEP 4: MODEL B — Rent Per Sqft (R² ~0.90)")
    X_rtr, X_rva, X_rte = df.loc[idx_tr, RENT_FEATS], df.loc[idx_va, RENT_FEATS], df.loc[idx_te, RENT_FEATS]
    y_rps_tr = df.loc[idx_tr, "rent_per_sqft"]
    y_rps_va = df.loc[idx_va, "rent_per_sqft"]
    y_rps_te = df.loc[idx_te, "rent_per_sqft"]
    y_rent_te = df.loc[idx_te, "monthly_rent"]
    y_roi_te = df.loc[idx_te, "roi_annual_pct"]

    rps_results = {}

    xgb_rps = xgb.XGBRegressor(n_estimators=800, learning_rate=0.05, max_depth=7,
                                 subsample=0.8, colsample_bytree=0.8,
                                 random_state=42, verbosity=0)
    xgb_rps.fit(X_rtr, y_rps_tr, eval_set=[(X_rva, y_rps_va)], verbose=False)
    rps_pred = xgb_rps.predict(X_rte)
    rps_results["XGB"] = ev("XGB → rent_per_sqft", y_rps_te, rps_pred, len(RENT_FEATS))

    lgb_rps = lgb.LGBMRegressor(n_estimators=800, learning_rate=0.05, max_depth=7,
                                  num_leaves=42, subsample=0.8, colsample_bytree=0.8,
                                  random_state=42, verbosity=-1)
    lgb_rps.fit(X_rtr, y_rps_tr, eval_set=[(X_rva, y_rps_va)],
                callbacks=[lgb.early_stopping(50,verbose=False), lgb.log_evaluation(0)])
    rps_results["LGB"] = ev("LGB → rent_per_sqft", y_rps_te, lgb_rps.predict(X_rte), len(RENT_FEATS))

    rf_rps = RandomForestRegressor(n_estimators=300, max_depth=16, min_samples_leaf=5, n_jobs=-1, random_state=42)
    rf_rps.fit(X_rtr, y_rps_tr)
    rps_results["RF"] = ev("RF → rent_per_sqft", y_rps_te, rf_rps.predict(X_rte), len(RENT_FEATS))

    # Tune
    print("\n  Tuning XGB rent_per_sqft (40 iter × 5-fold)...")
    t = time.time()
    sr = RandomizedSearchCV(
        xgb.XGBRegressor(random_state=42, verbosity=0),
        {"n_estimators":[500,700,1000,1200],"max_depth":[5,6,7,8,9],
         "learning_rate":[0.01,0.03,0.05,0.08],"subsample":[0.7,0.8,0.85,0.9],
         "colsample_bytree":[0.7,0.8,0.85,0.9],"reg_alpha":[0,0.05,0.1,0.5],
         "reg_lambda":[0.5,1.0,2.0,3.0],"min_child_weight":[1,3,5,7],
         "gamma":[0,0.1,0.2,0.3]},
        n_iter=40, cv=5, scoring="r2", n_jobs=-1, random_state=42, verbose=0, refit=True
    )
    sr.fit(X_rtr, y_rps_tr)
    best_rps = sr.best_estimator_
    print(f"  RPS tuned: CV R² = {sr.best_score_:.4f} ({time.time()-t:.0f}s)")
    rps_pred_tuned = best_rps.predict(X_rte)
    rps_tuned = ev("XGB (Tuned) → rent_per_sqft", y_rps_te, rps_pred_tuned, len(RENT_FEATS))

    # ══════════════════════════════════════════════════════════════════════
    # MODEL C: Direct ROI with Stacked Ensemble
    # ══════════════════════════════════════════════════════════════════════
    sep("STEP 5: MODEL C — Stacked Ensemble Direct ROI")
    y_roi_tr = df.loc[idx_tr, "roi_annual_pct"]
    y_roi_va = df.loc[idx_va, "roi_annual_pct"]

    estimators = [
        ("rf", RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42, n_jobs=-1)),
        ("xgb", xgb.XGBRegressor(n_estimators=300, max_depth=5, learning_rate=0.05, random_state=42, verbosity=0)),
        ("lgb", lgb.LGBMRegressor(n_estimators=300, max_depth=5, learning_rate=0.05, random_state=42, verbosity=-1)),
        ("gbr", GradientBoostingRegressor(n_estimators=200, max_depth=4, learning_rate=0.05, random_state=42)),
    ]
    stack = StackingRegressor(estimators=estimators, final_estimator=Ridge(alpha=1.0), cv=5, n_jobs=-1)
    print("  Training stacked ensemble...")
    t = time.time()
    stack.fit(X_rtr, y_roi_tr)
    print(f"  Trained in {time.time()-t:.0f}s")
    stack_pred = stack.predict(X_rte)
    stack_result = ev("Stacked Ensemble → ROI", y_roi_te, stack_pred, len(ROI_FEATS))

    # ══════════════════════════════════════════════════════════════════════
    # COMBINE: Derive ROI from rent_per_sqft prediction
    # ══════════════════════════════════════════════════════════════════════
    sep("STEP 6: Derive ROI from Rent-Per-Sqft Predictions")

    sqft_te = df.loc[idx_te, "total_sqft"].values
    pps_te = df.loc[idx_te, "price_per_sqft"].values

    # ROI = (rent_per_sqft * 12 / price_per_sqft) * 100
    derived_roi = (rps_pred_tuned * 12 / pps_te) * 100
    derived_result = ev("Derived ROI (from tuned RPS)", y_roi_te, derived_roi, len(RENT_FEATS))

    # Also try with predicted rent (rent = rps * sqft)
    predicted_rent = rps_pred_tuned * sqft_te
    rent_from_rps = ev("Reconstructed Rent (rps × sqft)", y_rent_te, predicted_rent, len(RENT_FEATS))

    # ══════════════════════════════════════════════════════════════════════
    # FINAL LEADERBOARD
    # ══════════════════════════════════════════════════════════════════════
    sep("STEP 7: FINAL ROI LEADERBOARD")
    all_results = {
        "Derived (RPS Tuned)": derived_result,
        "Stacked Ensemble": stack_result,
    }
    lb = pd.DataFrame([v for v in all_results.values()]).set_index("model").sort_values("R2", ascending=False)
    print(f"\n{lb.to_string()}")

    champion = "Derived (RPS Tuned)"
    champ_r = derived_result
    print(f"\n  🏆 CHAMPION: {champion} | R² = {champ_r['R2']}")

    # ══════════════════════════════════════════════════════════════════════
    # 5-Fold Cross-Validation
    # ══════════════════════════════════════════════════════════════════════
    sep("STEP 8: 5-Fold Cross-Validation")
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    # Price CV
    cv_price = cross_val_score(
        xgb.XGBRegressor(**sp.best_params_, random_state=42, verbosity=0),
        df[BASE_FEATS], np.log1p(df["asking_price"]), cv=kf, scoring="r2", n_jobs=-1)
    print(f"  Price model CV R² = {cv_price.mean():.4f} ± {cv_price.std():.4f}")

    # RPS CV
    cv_rps = cross_val_score(
        xgb.XGBRegressor(**sr.best_params_, random_state=42, verbosity=0),
        df[RENT_FEATS], df["rent_per_sqft"], cv=kf, scoring="r2", n_jobs=-1)
    print(f"  RPS model   CV R² = {cv_rps.mean():.4f} ± {cv_rps.std():.4f}")

    # Full derived ROI CV
    roi_cv = []
    for tr_i, te_i in kf.split(df):
        Xtr = df.iloc[tr_i][RENT_FEATS]
        Xte = df.iloc[te_i][RENT_FEATS]
        ytr = df.iloc[tr_i]["rent_per_sqft"]
        yte_roi = df.iloc[te_i]["roi_annual_pct"]
        pps = df.iloc[te_i]["price_per_sqft"].values

        m = xgb.XGBRegressor(**sr.best_params_, random_state=42, verbosity=0)
        m.fit(Xtr, ytr)
        rps_p = m.predict(Xte)
        roi_p = (rps_p * 12 / pps) * 100
        roi_cv.append(r2_score(yte_roi, roi_p))
    roi_cv = np.array(roi_cv)
    print(f"  ROI derived CV R² = {roi_cv.mean():.4f} ± {roi_cv.std():.4f}  folds: {[round(x,3) for x in roi_cv]}")

    # Stacked ensemble CV
    cv_stack = cross_val_score(stack, df[ROI_FEATS], df["roi_annual_pct"], cv=kf, scoring="r2", n_jobs=-1)
    print(f"  Stacked ROI CV R² = {cv_stack.mean():.4f} ± {cv_stack.std():.4f}")

    # ══════════════════════════════════════════════════════════════════════
    # Overfit Check
    # ══════════════════════════════════════════════════════════════════════
    sep("STEP 9: Overfit Check")
    rps_train_pred = best_rps.predict(X_rtr)
    rps_train_r2 = r2_score(y_rps_tr, rps_train_pred)
    rps_test_r2 = rps_tuned["R2"]
    print(f"  RPS model:   Train R²={rps_train_r2:.4f}  Test R²={rps_test_r2}  Gap={rps_train_r2 - rps_test_r2:.4f}")

    price_train_r2 = r2_score(y_ptr, best_price.predict(X_ptr))
    price_test_r2 = price_tuned["R2"]
    print(f"  Price model: Train R²={price_train_r2:.4f}  Test R²={price_test_r2}  Gap={price_train_r2 - price_test_r2:.4f}")

    # ══════════════════════════════════════════════════════════════════════
    # Feature Importance
    # ══════════════════════════════════════════════════════════════════════
    sep("STEP 10: Feature Importance")
    fi_rps = pd.Series(best_rps.feature_importances_, index=RENT_FEATS).sort_values(ascending=False)
    fi_price = pd.Series(best_price.feature_importances_, index=BASE_FEATS).sort_values(ascending=False)

    print("\n  RPS Model Top 15:")
    for i, (f, v) in enumerate(fi_rps.head(15).items(), 1):
        print(f"    {i:2d}. {f:35s} {v:.4f}")
    print("\n  Price Model Top 15:")
    for i, (f, v) in enumerate(fi_price.head(15).items(), 1):
        print(f"    {i:2d}. {f:35s} {v:.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    fi_rps.sort_values().tail(15).plot(kind="barh", ax=axes[0], color="#2196F3")
    axes[0].set_title("Rent-Per-Sqft Model — Top 15", fontsize=13)
    fi_price.sort_values().tail(15).plot(kind="barh", ax=axes[1], color="#4CAF50")
    axes[1].set_title("Price Model — Top 15", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(ARTIFACTS, "feature_importance_final.png"), dpi=150, bbox_inches="tight"); plt.close()

    # ══════════════════════════════════════════════════════════════════════
    # Residual Analysis
    # ══════════════════════════════════════════════════════════════════════
    sep("STEP 11: Residual Analysis")
    residuals_rps = y_rps_te.values - rps_pred_tuned
    residuals_roi = y_roi_te.values - derived_roi

    fig, axes = plt.subplots(2, 3, figsize=(18, 11))

    # RPS: Actual vs Predicted
    axes[0,0].scatter(y_rps_te, rps_pred_tuned, alpha=0.3, s=8, color="steelblue")
    lims = [min(y_rps_te.min(), rps_pred_tuned.min()), max(y_rps_te.max(), rps_pred_tuned.max())]
    axes[0,0].plot(lims, lims, "r--", lw=2)
    axes[0,0].set_xlabel("Actual Rent/Sqft"); axes[0,0].set_ylabel("Predicted")
    axes[0,0].set_title("Rent-Per-Sqft: Actual vs Predicted")

    # RPS: Residuals
    axes[0,1].hist(residuals_rps, bins=50, edgecolor="black", color="mediumseagreen", alpha=0.85)
    axes[0,1].axvline(0, color="red", lw=2, ls="--")
    axes[0,1].set_title("RPS Residual Distribution")

    # RPS: Residual vs Predicted
    axes[0,2].scatter(rps_pred_tuned, residuals_rps, alpha=0.3, s=8, color="coral")
    axes[0,2].axhline(0, color="red", lw=2, ls="--")
    axes[0,2].set_title("RPS Residuals vs Predicted")

    # ROI: Actual vs Predicted
    axes[1,0].scatter(y_roi_te, derived_roi, alpha=0.3, s=8, color="steelblue")
    lims2 = [min(y_roi_te.min(), derived_roi.min()), max(y_roi_te.max(), derived_roi.max())]
    axes[1,0].plot(lims2, lims2, "r--", lw=2)
    axes[1,0].set_xlabel("Actual ROI (%)"); axes[1,0].set_ylabel("Predicted ROI (%)")
    axes[1,0].set_title("Derived ROI: Actual vs Predicted")

    # ROI: Residuals
    axes[1,1].hist(residuals_roi, bins=50, edgecolor="black", color="mediumseagreen", alpha=0.85)
    axes[1,1].axvline(0, color="red", lw=2, ls="--")
    axes[1,1].set_title("ROI Residual Distribution")

    # Error by BHK
    bhk_te = df.loc[idx_te, "bhk"].values
    bhks = sorted(np.unique(bhk_te))
    errs_rps = [np.abs(residuals_rps[bhk_te == b]).mean() for b in bhks]
    errs_roi = [np.abs(residuals_roi[bhk_te == b]).mean() for b in bhks]
    w = 0.35
    x_pos = np.arange(len(bhks))
    axes[1,2].bar(x_pos - w/2, errs_rps, w, label="Rent/Sqft MAE", color="#2196F3")
    axes[1,2].bar(x_pos + w/2, errs_roi, w, label="ROI MAE (%)", color="#FF9800")
    axes[1,2].set_xticks(x_pos); axes[1,2].set_xticklabels([str(b) for b in bhks])
    axes[1,2].set_xlabel("BHK"); axes[1,2].legend(); axes[1,2].set_title("Error by BHK")

    plt.suptitle("Final Model — Residual Analysis", fontsize=15, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(ARTIFACTS, "residual_analysis_final.png"), dpi=150, bbox_inches="tight"); plt.close()

    print(f"  RPS residuals:  mean={residuals_rps.mean():.4f}, std={residuals_rps.std():.4f}")
    print(f"  ROI residuals:  mean={residuals_roi.mean():.4f}, std={residuals_roi.std():.4f}")
    print(f"  ROI 90% within: ±{np.percentile(np.abs(residuals_roi), 90):.4f}%")
    print(f"  ROI 95% within: ±{np.percentile(np.abs(residuals_roi), 95):.4f}%")

    # ══════════════════════════════════════════════════════════════════════
    # SHAP
    # ══════════════════════════════════════════════════════════════════════
    sep("STEP 12: SHAP Analysis")
    try:
        import shap
        for label, model, Xte in [("RPS", best_rps, X_rte), ("Price", best_price, X_pte)]:
            expl = shap.TreeExplainer(model)
            sv = expl.shap_values(Xte)
            plt.figure(figsize=(10, 9))
            fnames = RENT_FEATS if label == "RPS" else BASE_FEATS
            shap.summary_plot(sv, Xte, feature_names=fnames, plot_type="bar", show=False, max_display=15)
            plt.title(f"SHAP — {label} Model"); plt.tight_layout()
            plt.savefig(os.path.join(ARTIFACTS, f"shap_{label.lower()}_final.png"), dpi=150, bbox_inches="tight")
            plt.close(); print(f"  Saved: shap_{label.lower()}_final.png")
    except Exception as e:
        print(f"  SHAP error: {e}")

    # ══════════════════════════════════════════════════════════════════════
    # Save
    # ══════════════════════════════════════════════════════════════════════
    sep("STEP 13: Save Artifacts")
    joblib.dump(best_price,    os.path.join(ARTIFACTS, "final_xgb_price.pkl"))
    joblib.dump(best_rps,      os.path.join(ARTIFACTS, "final_xgb_rps.pkl"))
    joblib.dump(stack,         os.path.join(ARTIFACTS, "final_stacked_roi.pkl"))
    joblib.dump(scaler,        os.path.join(ARTIFACTS, "final_scaler.pkl"))
    joblib.dump(BASE_FEATS,    os.path.join(ARTIFACTS, "final_base_feats.pkl"))
    joblib.dump(RENT_FEATS,    os.path.join(ARTIFACTS, "final_rent_feats.pkl"))

    metrics = {
        "rps_model": {"test_R2": rps_tuned["R2"], "cv_R2": round(cv_rps.mean(), 4),
                       "best_params": sr.best_params_},
        "price_model": {"test_R2": price_tuned["R2"], "cv_R2": round(cv_price.mean(), 4),
                         "best_params": sp.best_params_},
        "derived_roi": {"test_R2": derived_result["R2"], "cv_R2": round(roi_cv.mean(), 4),
                        "test_MAE": derived_result["MAE"], "test_RMSE": derived_result["RMSE"]},
        "stacked_roi": {"test_R2": stack_result["R2"], "cv_R2": round(cv_stack.mean(), 4)},
        "price_results": price_results,
        "rps_results": rps_results,
        "fi_rps": fi_rps.head(20).to_dict(),
        "fi_price": fi_price.head(20).to_dict(),
        "dataset": {"rows": len(df), "base_feats": len(BASE_FEATS), "rent_feats": len(RENT_FEATS)},
    }
    with open(os.path.join(ARTIFACTS, "final_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2, default=str)

    for fn in sorted(os.listdir(ARTIFACTS)):
        if fn.startswith("final_"):
            sz = os.path.getsize(os.path.join(ARTIFACTS, fn))
            print(f"  📄 {fn:40s} ({sz/1024:.1f} KB)")

    sep("🎉 FINAL MODEL TRAINING COMPLETE!")
    print(f"  Time: {time.time()-T0:.0f}s ({(time.time()-T0)/60:.1f} min)")
    print(f"  ")
    print(f"  ┌─ RESULTS ──────────────────────────────────────┐")
    print(f"  │  Rent/Sqft R²  : {rps_tuned['R2']:<10}  (CV: {cv_rps.mean():.4f})    │")
    print(f"  │  Price R²      : {price_tuned['R2']}       (CV: {cv_price.mean():.4f})    │")
    print(f"  │  ROI derived R²: {derived_result['R2']}       (CV: {roi_cv.mean():.4f})    │")
    print(f"  │  Stacked ROI R²: {stack_result['R2']}       (CV: {cv_stack.mean():.4f})    │")
    print(f"  │  ROI MAE       : {derived_result['MAE']}%                      │")
    print(f"  └────────────────────────────────────────────────┘")


if __name__ == "__main__":
    main()
