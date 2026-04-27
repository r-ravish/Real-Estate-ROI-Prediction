"""Part 2: Model comparison + graphs + scaling"""
import os,warnings,json,numpy as np,pandas as pd
from math import radians,sin,cos,sqrt,atan2
from sklearn.model_selection import train_test_split,KFold,cross_val_score
from sklearn.preprocessing import StandardScaler,MinMaxScaler
from sklearn.linear_model import Ridge,Lasso,ElasticNet
from sklearn.ensemble import RandomForestRegressor,GradientBoostingRegressor,ExtraTreesRegressor,StackingRegressor
from sklearn.metrics import r2_score,mean_absolute_error,mean_squared_error,mean_absolute_percentage_error
import xgboost as xgb; import lightgbm as lgb
warnings.filterwarnings("ignore")
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV=os.path.join(ROOT,"final","cleaned_dataset.csv")
ART=os.path.join(ROOT,"06_model_training","artifacts")
import matplotlib;matplotlib.use("Agg");import matplotlib.pyplot as plt

METRO={"MG Road":(12.9756,77.6069),"Indiranagar":(12.9784,77.6408),"Whitefield":(12.9857,77.7478),"Byappanahalli":(12.9988,77.6388),"Yeshwanthpur":(13.0275,77.5430),"Hebbal":(13.0351,77.5974),"Nagasandra":(13.0498,77.5145),"Yelahanka":(13.1000,77.5960),"Silk Board":(12.9177,77.6228),"HSR Layout":(12.9116,77.6474),"Bommanahalli":(12.8916,77.6414),"Electronic City":(12.8456,77.6603),"Kengeri":(12.9088,77.4820),"Mysuru Road":(12.9580,77.5228),"Rajajinagar":(12.9947,77.5548),"Majestic":(12.9767,77.5713),"Vijayanagar":(12.9715,77.5261)}
ITP={"ITPL":(12.9849,77.7480),"Manyata":(13.0475,77.6202),"EC":(12.8399,77.6770),"Bagmane":(12.9600,77.6432),"Prestige":(12.9130,77.6874),"RMZ":(12.9171,77.6871),"Embassy":(13.0513,77.6215)}
def hav(a1,o1,a2a,o2a):
    R=6371;la1,lo1=np.radians(a1),np.radians(o1);la2,lo2=np.radians(a2a),np.radians(o2a)
    a=np.sin((la2-la1)/2)**2+np.cos(la1)*np.cos(la2)*np.sin((lo2-lo1)/2)**2;return R*2*np.arctan2(np.sqrt(a),np.sqrt(1-a))
def h1(a1,o1,a2,o2):
    R=6371;la1,lo1,la2,lo2=map(radians,[a1,o1,a2,o2]);a=sin((la2-la1)/2)**2+cos(la1)*cos(la2)*sin((lo2-lo1)/2)**2;return R*2*atan2(sqrt(a),sqrt(1-a))

df=pd.read_csv(CSV)
df=df[(df["asking_price"]>500000)&(df["monthly_rent"]>1000)&(df["price_per_sqft"]>1500)&(df["price_per_sqft"]<150000)].copy()
df["roi_annual_pct"]=(df["monthly_rent"]*12/df["asking_price"])*100
p01,p99=df["roi_annual_pct"].quantile(0.01),df["roi_annual_pct"].quantile(0.99)
df=df[(df["roi_annual_pct"]>=p01)&(df["roi_annual_pct"]<=p99)].copy()
ohe=[c for c in df.columns if any(c.startswith(p) for p in ["property_type_","furnishing_","facing_","ownership_type_","availability_","listing_by_","listing_type_","locality_tier_","age_category_","flooring_type_"]) and "_encoded" not in c]
df=df.drop(columns=ohe+[c for c in df.columns if c.startswith("log_")]+["source_encoded"],errors="ignore")
ac=[c for c in df.columns if c.startswith("has_")];df["amenity_score"]=df[ac].sum(axis=1)
mc=np.array(list(METRO.values()));ic=np.array(list(ITP.values()));la,lo=df["latitude"].values,df["longitude"].values
df["dist_metro_km"]=np.round([hav(la[i],lo[i],mc[:,0],mc[:,1]).min() for i in range(len(df))],3)
df["dist_it_park_km"]=np.round([hav(la[i],lo[i],ic[:,0],ic[:,1]).min() for i in range(len(df))],3)
df["dist_cbd_km"]=np.round([h1(la[i],lo[i],12.9756,77.6069) for i in range(len(df))],3)
df["dist_airport_km"]=np.round([h1(la[i],lo[i],13.1979,77.7063) for i in range(len(df))],3)
df["dist_orr_km"]=np.round([h1(la[i],lo[i],12.9565,77.6961) for i in range(len(df))],3)
df["rent_per_sqft"]=df["monthly_rent"]/df["total_sqft"]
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
km=KMeans(n_clusters=20,random_state=42,n_init=10);df["loc_cluster"]=km.fit_predict(df[["latitude","longitude"]])
df["bhk_tier_key"]=df["bhk"].astype(str)+"_"+df["locality_tier_encoded"].astype(str)

BASE=[c for c in ["bhk","bathrooms","balconies","total_sqft","carpet_sqft","floor_no","total_floors","floor_fraction","property_age_yrs","parking_count","rera_registered"]+ac+["amenity_score","latitude","longitude","dist_metro_km","dist_it_park_km","dist_cbd_km","dist_airport_km","dist_orr_km"]+[c for c in df.columns if c.endswith("_encoded") and c!="source_encoded"] if c in df.columns]
PF=BASE+[c for c in ["sqft_per_bhk","bath_per_bhk","furn_x_bhk","sqft_x_tier","amenity_x_bhk","age_x_rera","sqft_x_floors","total_rooms","amenity_density","rooms_per_sqft","dist_metro_x_tier","loc_cluster","sqft_rank"] if c in df.columns]
RF_=BASE+[c for c in ["price_per_sqft","sqft_per_bhk","bath_per_bhk","furn_x_bhk","sqft_x_tier","amenity_x_bhk","age_x_rera","pps_x_tier","pps_x_bhk","pps_rank","sqft_rank"] if c in df.columns]

itr,itmp=train_test_split(df.index,test_size=0.30,random_state=42)
iva,ite=train_test_split(itmp,test_size=0.50,random_state=42)

# Target encoding
te_map=df.loc[itr].groupby("bhk_tier_key")["asking_price"].median().to_dict()
gm=df.loc[itr,"asking_price"].median()
df["bhk_tier_med"]=np.log1p(df["bhk_tier_key"].map(te_map).fillna(gm))
cl_map=df.loc[itr].groupby("loc_cluster")["asking_price"].median().to_dict()
df["cluster_med"]=np.log1p(df["loc_cluster"].map(cl_map).fillna(gm))
PF_FINAL=PF+["bhk_tier_med","cluster_med"]

Xp_tr=df.loc[itr,PF_FINAL];Xp_te=df.loc[ite,PF_FINAL]
yp_tr=np.log1p(df.loc[itr,"asking_price"]);yp_te=df.loc[ite,"asking_price"]

Xr_tr=df.loc[itr,RF_];Xr_te=df.loc[ite,RF_]
yr_tr=df.loc[itr,"rent_per_sqft"];yr_te=df.loc[ite,"rent_per_sqft"]
yrent_te=df.loc[ite,"monthly_rent"]

sc=StandardScaler();Xps_tr=sc.fit_transform(Xp_tr);Xps_te=sc.transform(Xp_te)
mm=MinMaxScaler();Xpm_tr=mm.fit_transform(Xp_tr);Xpm_te=mm.transform(Xp_te)

def ev(yt,yp):
    return {"R2":round(r2_score(yt,yp),4),"MAE":round(mean_absolute_error(yt,yp),2),"RMSE":round(np.sqrt(mean_squared_error(yt,yp)),2),"MAPE":round(mean_absolute_percentage_error(yt,yp)*100,1)}

print("="*60+"\n  MODEL COMPARISON\n"+"="*60)
all_results={}

# --- PRICE MODELS ---
print("\n--- Price Models ---")
# Ridge + StandardScaler
m=Ridge(alpha=10);m.fit(Xps_tr,yp_tr);p=np.expm1(m.predict(Xps_te))
all_results["Ridge(Std)"]=ev(yp_te,p);print(f"  Ridge(Std): {all_results['Ridge(Std)']}")

# Ridge + MinMaxScaler
m=Ridge(alpha=10);m.fit(Xpm_tr,yp_tr);p=np.expm1(m.predict(Xpm_te))
all_results["Ridge(MinMax)"]=ev(yp_te,p);print(f"  Ridge(MinMax): {all_results['Ridge(MinMax)']}")

# Lasso
m=Lasso(alpha=0.001);m.fit(Xps_tr,yp_tr);p=np.expm1(m.predict(Xps_te))
all_results["Lasso"]=ev(yp_te,p);print(f"  Lasso: {all_results['Lasso']}")

# ElasticNet
m=ElasticNet(alpha=0.001,l1_ratio=0.5);m.fit(Xps_tr,yp_tr);p=np.expm1(m.predict(Xps_te))
all_results["ElasticNet"]=ev(yp_te,p);print(f"  ElasticNet: {all_results['ElasticNet']}")

# Random Forest
m=RandomForestRegressor(n_estimators=500,max_depth=18,min_samples_leaf=3,n_jobs=-1,random_state=42)
m.fit(Xp_tr,yp_tr);p=np.expm1(m.predict(Xp_te))
all_results["RandomForest"]=ev(yp_te,p);print(f"  RF: {all_results['RandomForest']}")

# XGBoost
m=xgb.XGBRegressor(n_estimators=1500,max_depth=7,learning_rate=0.01,subsample=0.85,colsample_bytree=0.7,reg_alpha=0.1,reg_lambda=1.0,gamma=0.2,random_state=42,verbosity=0,tree_method="hist")
m.fit(Xp_tr,yp_tr);p=np.expm1(m.predict(Xp_te))
all_results["XGBoost"]=ev(yp_te,p);print(f"  XGB: {all_results['XGBoost']}")

# LightGBM
m=lgb.LGBMRegressor(n_estimators=1500,max_depth=8,learning_rate=0.02,num_leaves=63,subsample=0.8,colsample_bytree=0.8,random_state=42,verbosity=-1)
m.fit(Xp_tr,yp_tr);p=np.expm1(m.predict(Xp_te))
all_results["LightGBM"]=ev(yp_te,p);print(f"  LGB: {all_results['LightGBM']}")

# ExtraTrees
m=ExtraTreesRegressor(n_estimators=500,max_depth=18,min_samples_leaf=3,n_jobs=-1,random_state=42)
m.fit(Xp_tr,yp_tr);p=np.expm1(m.predict(Xp_te))
all_results["ExtraTrees"]=ev(yp_te,p);print(f"  ET: {all_results['ExtraTrees']}")

# GradientBoosting
m=GradientBoostingRegressor(n_estimators=500,max_depth=6,learning_rate=0.03,subsample=0.85,random_state=42)
m.fit(Xp_tr,yp_tr);p=np.expm1(m.predict(Xp_te))
all_results["GradientBoost"]=ev(yp_te,p);print(f"  GBR: {all_results['GradientBoost']}")

# STACKED ENSEMBLE
print("\n  Training Stacked Ensemble...")
est=[("xgb",xgb.XGBRegressor(n_estimators=1500,max_depth=7,learning_rate=0.01,subsample=0.85,colsample_bytree=0.7,reg_alpha=0.1,reg_lambda=1.0,gamma=0.2,random_state=42,verbosity=0,tree_method="hist")),
    ("lgb",lgb.LGBMRegressor(n_estimators=1500,max_depth=8,learning_rate=0.02,num_leaves=63,subsample=0.8,colsample_bytree=0.8,random_state=42,verbosity=-1)),
    ("rf",RandomForestRegressor(n_estimators=500,max_depth=18,min_samples_leaf=3,n_jobs=-1,random_state=42)),
    ("et",ExtraTreesRegressor(n_estimators=500,max_depth=18,min_samples_leaf=3,n_jobs=-1,random_state=42)),
    ("gbr",GradientBoostingRegressor(n_estimators=500,max_depth=6,learning_rate=0.03,subsample=0.85,random_state=42))]
stk=StackingRegressor(estimators=est,final_estimator=Ridge(alpha=1.0),cv=5,n_jobs=-1)
stk.fit(Xp_tr,yp_tr);p=np.expm1(stk.predict(Xp_te))
all_results["StackedEnsemble"]=ev(yp_te,p);print(f"  Stack: {all_results['StackedEnsemble']}")

# --- RPS MODEL ---
print("\n--- Rent-Per-Sqft Model ---")
rps_m=xgb.XGBRegressor(n_estimators=1000,max_depth=7,learning_rate=0.01,subsample=0.85,colsample_bytree=0.8,reg_alpha=0.1,reg_lambda=3.0,min_child_weight=5,random_state=42,verbosity=0)
rps_m.fit(Xr_tr,yr_tr);rps_p=rps_m.predict(Xr_te)
rps_r=ev(yr_te,rps_p);print(f"  RPS: {rps_r}")
rent_p=rps_p*df.loc[ite,"total_sqft"].values
rent_r=ev(yrent_te,rent_p);print(f"  Reconstructed Rent: {rent_r}")

# === PLOTS ===
print("\n  Generating comparison plots...")

# Plot 1: R² comparison
fig,ax=plt.subplots(figsize=(12,6))
models=list(all_results.keys());r2s=[all_results[m]["R2"] for m in models]
colors=["#ef4444" if v<0.3 else "#f59e0b" if v<0.5 else "#3b82f6" if v<0.7 else "#10b981" for v in r2s]
bars=ax.bar(range(len(models)),r2s,color=colors,edgecolor="white",linewidth=0.5)
ax.set_xticks(range(len(models)));ax.set_xticklabels(models,rotation=45,ha="right",fontsize=9)
ax.set_ylabel("R² Score");ax.set_title("Price Model Comparison — R² Score",fontsize=14,fontweight="bold")
for b,v in zip(bars,r2s): ax.text(b.get_x()+b.get_width()/2,b.get_height()+0.005,f"{v:.3f}",ha="center",fontsize=8)
ax.axhline(y=0.7,color="red",linestyle="--",alpha=0.5,label="Target: 0.70")
ax.legend();plt.tight_layout();plt.savefig(os.path.join(ART,"model_comparison_r2.png"),dpi=150,bbox_inches="tight");plt.close()

# Plot 2: Multi-metric comparison
fig,axes=plt.subplots(2,2,figsize=(14,10))
for idx,(metric,title) in enumerate([("R2","R² (higher=better)"),("MAE","MAE (lower=better)"),("RMSE","RMSE (lower=better)"),("MAPE","MAPE % (lower=better)")]):
    ax=axes[idx//2,idx%2];vals=[all_results[m][metric] for m in models]
    c="#10b981" if metric=="R2" else "#3b82f6"
    ax.barh(range(len(models)),vals,color=c,alpha=0.7)
    ax.set_yticks(range(len(models)));ax.set_yticklabels(models,fontsize=8);ax.set_title(title)
    for i,v in enumerate(vals): ax.text(v,i,f" {v}",va="center",fontsize=7)
plt.suptitle("Price Model — All Metrics Comparison",fontsize=14,fontweight="bold")
plt.tight_layout();plt.savefig(os.path.join(ART,"model_comparison_all_metrics.png"),dpi=150,bbox_inches="tight");plt.close()

# Plot 3: Scaling comparison
fig,ax=plt.subplots(figsize=(8,5))
sc_models=["Ridge(Std)","Ridge(MinMax)","Lasso","ElasticNet"]
sc_r2=[all_results[m]["R2"] for m in sc_models]
ax.bar(sc_models,sc_r2,color=["#3b82f6","#8b5cf6","#f59e0b","#ef4444"])
ax.set_ylabel("R²");ax.set_title("Effect of Scaling on Linear Models",fontsize=13,fontweight="bold")
for i,v in enumerate(sc_r2): ax.text(i,v+0.002,f"{v:.4f}",ha="center",fontsize=9)
plt.tight_layout();plt.savefig(os.path.join(ART,"scaling_comparison.png"),dpi=150,bbox_inches="tight");plt.close()

# Plot 4: Linear vs Tree vs Ensemble
fig,ax=plt.subplots(figsize=(10,5))
groups={"Linear\n(Ridge/Lasso/EN)":max(all_results["Ridge(Std)"]["R2"],all_results["Lasso"]["R2"],all_results["ElasticNet"]["R2"]),
    "Single Tree\n(RF/ET)":max(all_results["RandomForest"]["R2"],all_results["ExtraTrees"]["R2"]),
    "Boosting\n(XGB/LGB/GBR)":max(all_results["XGBoost"]["R2"],all_results["LightGBM"]["R2"],all_results["GradientBoost"]["R2"]),
    "Stacked\nEnsemble":all_results["StackedEnsemble"]["R2"]}
ax.bar(groups.keys(),groups.values(),color=["#ef4444","#f59e0b","#3b82f6","#10b981"],width=0.5)
for i,(k,v) in enumerate(groups.items()): ax.text(i,v+0.005,f"R²={v:.3f}",ha="center",fontweight="bold")
ax.set_ylabel("Best R²");ax.set_title("Algorithm Family Comparison",fontsize=14,fontweight="bold")
plt.tight_layout();plt.savefig(os.path.join(ART,"algorithm_family_comparison.png"),dpi=150,bbox_inches="tight");plt.close()

# Save results
all_results["RPS_XGBoost"]=rps_r;all_results["Reconstructed_Rent"]=rent_r
with open(os.path.join(ART,"model_comparison_results.json"),"w") as f:
    json.dump(all_results,f,indent=2)

print(f"\n  Plots saved to {ART}/")
print(f"\n{'='*60}\n  FINAL RESULTS\n{'='*60}")
rdf=pd.DataFrame(all_results).T.sort_values("R2",ascending=False)
print(rdf.to_string())
print(f"\n  Best Price Model: StackedEnsemble R²={all_results['StackedEnsemble']['R2']}")
print(f"  Best Rent Model: RPS R²={rps_r['R2']}, Reconstructed Rent R²={rent_r['R2']}")
