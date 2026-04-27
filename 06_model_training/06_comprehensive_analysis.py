"""
06_comprehensive_analysis.py - Part 1: Data prep + Feature Selection + PCA
Run this first, then Part 2 handles model training.
"""
import os, warnings, json, joblib
import numpy as np, pandas as pd
from math import radians, sin, cos, sqrt, atan2
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.feature_selection import VarianceThreshold, f_regression, mutual_info_regression, RFE
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb
warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV = os.path.join(ROOT, "final", "cleaned_dataset.csv")
ART = os.path.join(ROOT, "06_model_training", "artifacts")
os.makedirs(ART, exist_ok=True)

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

METRO = {"MG Road":(12.9756,77.6069),"Indiranagar":(12.9784,77.6408),"Whitefield":(12.9857,77.7478),
    "Byappanahalli":(12.9988,77.6388),"Yeshwanthpur":(13.0275,77.5430),"Hebbal":(13.0351,77.5974),
    "Nagasandra":(13.0498,77.5145),"Yelahanka":(13.1000,77.5960),"Silk Board":(12.9177,77.6228),
    "HSR Layout":(12.9116,77.6474),"Bommanahalli":(12.8916,77.6414),"Electronic City":(12.8456,77.6603),
    "Kengeri":(12.9088,77.4820),"Mysuru Road":(12.9580,77.5228),"Rajajinagar":(12.9947,77.5548),
    "Majestic":(12.9767,77.5713),"Vijayanagar":(12.9715,77.5261)}
IT = {"ITPL":(12.9849,77.7480),"Manyata":(13.0475,77.6202),"EC":(12.8399,77.6770),
    "Bagmane":(12.9600,77.6432),"Prestige":(12.9130,77.6874),"RMZ":(12.9171,77.6871),"Embassy":(13.0513,77.6215)}

def hav(la1,lo1,la2a,lo2a):
    R=6371.0; a1,o1=np.radians(la1),np.radians(lo1); a2,o2=np.radians(la2a),np.radians(lo2a)
    a=np.sin((a2-a1)/2)**2+np.cos(a1)*np.cos(a2)*np.sin((o2-o1)/2)**2
    return R*2*np.arctan2(np.sqrt(a),np.sqrt(1-a))
def h1(la1,lo1,la2,lo2):
    R=6371.0; a1,o1,a2,o2=map(radians,[la1,lo1,la2,lo2])
    a=sin((a2-a1)/2)**2+cos(a1)*cos(a2)*sin((o2-o1)/2)**2
    return R*2*atan2(sqrt(a),sqrt(1-a))

print("="*60+"\n  COMPREHENSIVE ML ANALYSIS\n"+"="*60)

# === LOAD & CLEAN ===
df=pd.read_csv(CSV); print(f"Raw: {len(df)} rows x {df.shape[1]} cols")
df=df[(df["asking_price"]>500000)&(df["monthly_rent"]>1000)&(df["price_per_sqft"]>1500)&(df["price_per_sqft"]<150000)].copy()
df["roi_annual_pct"]=(df["monthly_rent"]*12/df["asking_price"])*100
p01,p99=df["roi_annual_pct"].quantile(0.01),df["roi_annual_pct"].quantile(0.99)
df=df[(df["roi_annual_pct"]>=p01)&(df["roi_annual_pct"]<=p99)].copy()

ohe=[c for c in df.columns if any(c.startswith(p) for p in ["property_type_","furnishing_","facing_","ownership_type_","availability_","listing_by_","listing_type_","locality_tier_","age_category_","flooring_type_"]) and "_encoded" not in c]
log_c=[c for c in df.columns if c.startswith("log_")]
df=df.drop(columns=ohe+log_c+["source_encoded"],errors="ignore")

amenity_cols=[c for c in df.columns if c.startswith("has_")]
df["amenity_score"]=df[amenity_cols].sum(axis=1)

mc=np.array(list(METRO.values())); ic=np.array(list(IT.values()))
la,lo=df["latitude"].values,df["longitude"].values
df["dist_metro_km"]=np.round([hav(la[i],lo[i],mc[:,0],mc[:,1]).min() for i in range(len(df))],3)
df["dist_it_park_km"]=np.round([hav(la[i],lo[i],ic[:,0],ic[:,1]).min() for i in range(len(df))],3)
df["dist_cbd_km"]=np.round([h1(la[i],lo[i],12.9756,77.6069) for i in range(len(df))],3)
df["dist_airport_km"]=np.round([h1(la[i],lo[i],13.1979,77.7063) for i in range(len(df))],3)
df["dist_orr_km"]=np.round([h1(la[i],lo[i],12.9565,77.6961) for i in range(len(df))],3)

df["rent_per_sqft"]=df["monthly_rent"]/df["total_sqft"]

# Feature engineering
df["sqft_per_bhk"]=df["total_sqft"]/df["bhk"].clip(lower=1)
df["bath_per_bhk"]=df["bathrooms"]/df["bhk"].clip(lower=1)
df["furn_x_bhk"]=df["furnishing_encoded"]*df["bhk"]
df["sqft_x_tier"]=df["total_sqft"]*df["locality_tier_encoded"]
df["amenity_x_bhk"]=df["amenity_score"]*df["bhk"]
df["age_x_rera"]=df["property_age_yrs"]*df["rera_registered"]
df["pps_x_tier"]=df["price_per_sqft"]*df["locality_tier_encoded"]
df["pps_x_bhk"]=df["price_per_sqft"]*df["bhk"]
df["pps_rank"]=df.groupby("bhk")["price_per_sqft"].rank(pct=True)
df["sqft_rank"]=df.groupby("bhk")["total_sqft"].rank(pct=True)
df["sqft_x_floors"]=df["total_sqft"]*df["total_floors"]
df["total_rooms"]=df["bhk"]+df["bathrooms"]+df["balconies"]
df["amenity_density"]=df["amenity_score"]/(df["total_sqft"]/1000).clip(lower=0.1)
df["rooms_per_sqft"]=df["total_rooms"]/(df["total_sqft"]/1000).clip(lower=0.1)
df["dist_metro_x_tier"]=df["dist_metro_km"]*df["locality_tier_encoded"]
from sklearn.cluster import KMeans
km=KMeans(n_clusters=20,random_state=42,n_init=10)
df["loc_cluster"]=km.fit_predict(df[["latitude","longitude"]])

print(f"Clean: {len(df)} rows")

# === FEATURES ===
BASE=[c for c in ["bhk","bathrooms","balconies","total_sqft","carpet_sqft","floor_no","total_floors",
    "floor_fraction","property_age_yrs","parking_count","rera_registered"]+amenity_cols+[
    "amenity_score","latitude","longitude","dist_metro_km","dist_it_park_km","dist_cbd_km",
    "dist_airport_km","dist_orr_km"]+[c for c in df.columns if c.endswith("_encoded") and c!="source_encoded"] if c in df.columns]
PRICE_F=BASE+[c for c in ["sqft_per_bhk","bath_per_bhk","furn_x_bhk","sqft_x_tier","amenity_x_bhk",
    "age_x_rera","sqft_x_floors","total_rooms","amenity_density","rooms_per_sqft",
    "dist_metro_x_tier","loc_cluster","sqft_rank"] if c in df.columns]
RENT_F=BASE+[c for c in ["price_per_sqft","sqft_per_bhk","bath_per_bhk","furn_x_bhk","sqft_x_tier",
    "amenity_x_bhk","age_x_rera","pps_x_tier","pps_x_bhk","pps_rank","sqft_rank"] if c in df.columns]

# === SPLIT ===
idx_tr,idx_tmp=train_test_split(df.index,test_size=0.30,random_state=42)
idx_va,idx_te=train_test_split(idx_tmp,test_size=0.50,random_state=42)
print(f"Split: Train={len(idx_tr)} Val={len(idx_va)} Test={len(idx_te)}")

X_tr=df.loc[idx_tr,PRICE_F]; X_te=df.loc[idx_te,PRICE_F]
y_tr=np.log1p(df.loc[idx_tr,"asking_price"]); y_te_raw=df.loc[idx_te,"asking_price"]

results = {}

# =============================================
# FEATURE SELECTION METHODS
# =============================================
print("\n"+"="*60+"\n  FEATURE SELECTION METHODS\n"+"="*60)

# 1. Filter: Variance Threshold
print("\n--- Filter: Variance Threshold ---")
vt = VarianceThreshold(threshold=0.01)
vt.fit(X_tr)
low_var = [f for f,v in zip(PRICE_F, vt.variances_) if v < 0.01]
print(f"  Low variance features (<0.01): {low_var if low_var else 'None'}")
var_df = pd.DataFrame({"feature":PRICE_F,"variance":vt.variances_}).sort_values("variance",ascending=False)
print(f"  Top 5 variance: {list(var_df.head(5).itertuples(index=False,name=None))}")
results["variance_threshold"] = var_df.to_dict("records")

# 2. Filter: Pearson Correlation
print("\n--- Filter: Pearson Correlation with Price ---")
corr_with_price = df.loc[idx_tr, PRICE_F].corrwith(df.loc[idx_tr,"asking_price"]).abs().sort_values(ascending=False)
print("  Top 10 correlated features:")
for f,v in corr_with_price.head(10).items():
    print(f"    {f:35s} r={v:.4f}")
results["pearson_top10"] = corr_with_price.head(10).to_dict()

# 3. Filter: F-Regression (ANOVA for numeric)
print("\n--- Filter: F-Regression Scores ---")
f_scores, f_pvals = f_regression(X_tr.fillna(0), y_tr)
f_df = pd.DataFrame({"feature":PRICE_F,"f_score":f_scores,"p_value":f_pvals}).sort_values("f_score",ascending=False)
print("  Top 10 F-scores:")
for _,r in f_df.head(10).iterrows():
    print(f"    {r['feature']:35s} F={r['f_score']:.1f}  p={r['p_value']:.2e}")

# 4. Filter: Mutual Information
print("\n--- Filter: Mutual Information ---")
mi = mutual_info_regression(X_tr.fillna(0), y_tr, random_state=42, n_neighbors=5)
mi_df = pd.DataFrame({"feature":PRICE_F,"mi_score":mi}).sort_values("mi_score",ascending=False)
print("  Top 10 MI scores:")
for _,r in mi_df.head(10).iterrows():
    print(f"    {r['feature']:35s} MI={r['mi_score']:.4f}")

# 5. Wrapper: RFE (Recursive Feature Elimination)
print("\n--- Wrapper: RFE (Ridge, select 20) ---")
scaler=StandardScaler(); X_tr_s=scaler.fit_transform(X_tr.fillna(0)); X_te_s=scaler.transform(X_te.fillna(0))
rfe = RFE(Ridge(alpha=10), n_features_to_select=20, step=3)
rfe.fit(X_tr_s, y_tr)
rfe_selected = [f for f,s in zip(PRICE_F, rfe.support_) if s]
print(f"  RFE selected {len(rfe_selected)} features: {rfe_selected}")

# 6. Embedded: XGBoost Feature Importance
print("\n--- Embedded: XGBoost Importance ---")
xgb_fi = xgb.XGBRegressor(n_estimators=500,max_depth=6,learning_rate=0.05,random_state=42,verbosity=0)
xgb_fi.fit(X_tr.fillna(0), y_tr)
fi = pd.Series(xgb_fi.feature_importances_,index=PRICE_F).sort_values(ascending=False)
print("  Top 10:")
for f,v in fi.head(10).items():
    print(f"    {f:35s} imp={v:.4f}")

# PLOT: Feature selection comparison
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
corr_with_price.head(15).plot(kind="barh",ax=axes[0,0],color="#3b82f6"); axes[0,0].set_title("Pearson Correlation (Top 15)")
f_df.head(15).set_index("feature")["f_score"].plot(kind="barh",ax=axes[0,1],color="#8b5cf6"); axes[0,1].set_title("F-Regression Score (Top 15)")
mi_df.head(15).set_index("feature")["mi_score"].plot(kind="barh",ax=axes[1,0],color="#10b981"); axes[1,0].set_title("Mutual Information (Top 15)")
fi.head(15).plot(kind="barh",ax=axes[1,1],color="#f59e0b"); axes[1,1].set_title("XGBoost Importance (Top 15)")
plt.suptitle("Feature Selection Methods Comparison",fontsize=16,fontweight="bold")
plt.tight_layout(); plt.savefig(os.path.join(ART,"feature_selection_comparison.png"),dpi=150,bbox_inches="tight"); plt.close()
print(f"\n  Saved: feature_selection_comparison.png")

# =============================================
# PCA - PRINCIPAL COMPONENT ANALYSIS
# =============================================
print("\n"+"="*60+"\n  PCA - PRINCIPAL COMPONENT ANALYSIS\n"+"="*60)

# Step 1: Data Centering (mean=0, std=1)
print("\n--- Step 1: Data Centering ---")
pca_scaler = StandardScaler()
X_tr_centered = pca_scaler.fit_transform(X_tr.fillna(0))
X_te_centered = pca_scaler.transform(X_te.fillna(0))
print(f"  Mean after centering: {X_tr_centered.mean(axis=0).mean():.6f} (should be ~0)")
print(f"  Std after centering: {X_tr_centered.std(axis=0).mean():.6f} (should be ~1)")

# Step 2: Covariance Matrix
print("\n--- Step 2: Covariance Matrix ---")
cov_matrix = np.cov(X_tr_centered, rowvar=False)
print(f"  Covariance matrix shape: {cov_matrix.shape}")

# Step 3: Eigen decomposition
print("\n--- Step 3: Eigen Decomposition ---")
eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
sorted_idx = np.argsort(eigenvalues)[::-1]
eigenvalues = eigenvalues[sorted_idx]
eigenvectors = eigenvectors[:, sorted_idx]
print(f"  Top 5 eigenvalues: {eigenvalues[:5].round(2)}")
explained_var = eigenvalues / eigenvalues.sum()
cumulative_var = np.cumsum(explained_var)
print(f"  Variance explained by PC1: {explained_var[0]*100:.1f}%")
print(f"  Cumulative variance (5 PCs): {cumulative_var[4]*100:.1f}%")
print(f"  Components for 95% variance: {np.argmax(cumulative_var >= 0.95) + 1}")

# Step 4: Sort & Select
n_components_95 = np.argmax(cumulative_var >= 0.95) + 1
print(f"\n--- Step 4: Selected {n_components_95} components for 95% variance ---")

# Step 5: Transform
print("\n--- Step 5: Transform X_new = Z * Vk ---")
Vk = eigenvectors[:, :n_components_95]
X_tr_pca = X_tr_centered @ Vk
X_te_pca = X_te_centered @ Vk
print(f"  Original shape: {X_tr_centered.shape} -> PCA shape: {X_tr_pca.shape}")

# Step 6: Reconstruction Error
print("\n--- Step 6: Reconstruction Error ---")
X_reconstructed = X_tr_pca @ Vk.T
recon_error = np.mean((X_tr_centered - X_reconstructed)**2)
print(f"  Mean reconstruction error: {recon_error:.6f}")

# Also use sklearn PCA for verification
pca_sklearn = PCA(n_components=n_components_95)
X_tr_pca_sk = pca_sklearn.fit_transform(X_tr_centered)
print(f"  Sklearn PCA explained variance: {pca_sklearn.explained_variance_ratio_.sum()*100:.1f}%")

# PCA Scree Plot
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].bar(range(1, min(21, len(explained_var)+1)), explained_var[:20]*100, color="#3b82f6", alpha=0.7)
axes[0].set_xlabel("Principal Component"); axes[0].set_ylabel("Variance Explained (%)")
axes[0].set_title("Scree Plot"); axes[0].set_xticks(range(1,21))
axes[1].plot(range(1, len(cumulative_var)+1), cumulative_var*100, "b-o", markersize=3)
axes[1].axhline(y=95, color="r", linestyle="--", label="95% threshold")
axes[1].axvline(x=n_components_95, color="g", linestyle="--", label=f"{n_components_95} components")
axes[1].set_xlabel("Number of Components"); axes[1].set_ylabel("Cumulative Variance (%)")
axes[1].set_title("Cumulative Variance Explained"); axes[1].legend()
plt.suptitle("PCA Analysis", fontsize=14, fontweight="bold")
plt.tight_layout(); plt.savefig(os.path.join(ART,"pca_analysis.png"),dpi=150,bbox_inches="tight"); plt.close()
print(f"  Saved: pca_analysis.png")

# Train model WITH and WITHOUT PCA for comparison
print("\n--- PCA vs No-PCA Model Comparison ---")
from sklearn.metrics import r2_score, mean_absolute_error

# Without PCA
ridge_no_pca = Ridge(alpha=10); ridge_no_pca.fit(X_tr_s, y_tr)
pred_no_pca = np.expm1(ridge_no_pca.predict(X_te_s))
r2_no_pca = r2_score(y_te_raw, pred_no_pca)

# With PCA
ridge_pca = Ridge(alpha=10); ridge_pca.fit(X_tr_pca, y_tr)
pred_pca = np.expm1(ridge_pca.predict(X_te_pca))
r2_pca = r2_score(y_te_raw, pred_pca)

print(f"  Ridge WITHOUT PCA: R² = {r2_no_pca:.4f}")
print(f"  Ridge WITH PCA ({n_components_95} components): R² = {r2_pca:.4f}")
print(f"  Verdict: {'PCA helps' if r2_pca > r2_no_pca else 'PCA does NOT help (trees are better)'}")

# Save all results
analysis_results = {
    "feature_selection": {
        "variance_low": low_var,
        "pearson_top10": {k:round(v,4) for k,v in corr_with_price.head(10).items()},
        "rfe_selected": rfe_selected,
        "xgb_top10": {k:round(v,4) for k,v in fi.head(10).items()},
    },
    "pca": {
        "n_components_95pct": int(n_components_95),
        "total_features": len(PRICE_F),
        "eigenvalues_top5": eigenvalues[:5].round(4).tolist(),
        "cumulative_var_5pc": round(cumulative_var[4]*100, 1),
        "reconstruction_error": round(recon_error, 6),
        "ridge_r2_no_pca": round(r2_no_pca, 4),
        "ridge_r2_with_pca": round(r2_pca, 4),
    }
}
with open(os.path.join(ART, "comprehensive_analysis.json"), "w") as f:
    json.dump(analysis_results, f, indent=2)

print(f"\n{'='*60}\n  PART 1 COMPLETE - Feature Selection + PCA\n{'='*60}")
print(f"  Artifacts saved to: {ART}/")
