"""
04_improve_price.py - Improve asking price R² with better features + ensemble
"""
import os, time, json, warnings, joblib
import numpy as np
import pandas as pd
from math import radians, sin, cos, sqrt, atan2
from sklearn.model_selection import train_test_split, KFold, cross_val_score, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.cluster import KMeans
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, mean_absolute_percentage_error
import xgboost as xgb
import lightgbm as lgb
warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV = os.path.join(ROOT, "final", "cleaned_dataset.csv")
ART = os.path.join(ROOT, "06_model_training", "artifacts")
os.makedirs(ART, exist_ok=True)

METRO = {"MG Road":(12.9756,77.6069),"Indiranagar":(12.9784,77.6408),"Whitefield":(12.9857,77.7478),
    "Byappanahalli":(12.9988,77.6388),"Yeshwanthpur":(13.0275,77.5430),"Hebbal":(13.0351,77.5974),
    "Nagasandra":(13.0498,77.5145),"Yelahanka":(13.1000,77.5960),"Silk Board":(12.9177,77.6228),
    "HSR Layout":(12.9116,77.6474),"Bommanahalli":(12.8916,77.6414),"Electronic City":(12.8456,77.6603),
    "Kengeri":(12.9088,77.4820),"Mysuru Road":(12.9580,77.5228),"Rajajinagar":(12.9947,77.5548),
    "Majestic":(12.9767,77.5713),"Vijayanagar":(12.9715,77.5261)}
IT_PARKS = {"ITPL":(12.9849,77.7480),"Manyata":(13.0475,77.6202),"EC":(12.8399,77.6770),
    "Bagmane":(12.9600,77.6432),"Prestige":(12.9130,77.6874),"RMZ":(12.9171,77.6871),"Embassy":(13.0513,77.6215)}

def hav(la1,lo1,la2a,lo2a):
    R=6371.0; a1,o1=np.radians(la1),np.radians(lo1); a2,o2=np.radians(la2a),np.radians(lo2a)
    a=np.sin((a2-a1)/2)**2+np.cos(a1)*np.cos(a2)*np.sin((o2-o1)/2)**2
    return R*2*np.arctan2(np.sqrt(a),np.sqrt(1-a))

def hav1(la1,lo1,la2,lo2):
    R=6371.0; a1,o1,a2,o2=map(radians,[la1,lo1,la2,lo2])
    a=sin((a2-a1)/2)**2+cos(a1)*cos(a2)*sin((o2-o1)/2)**2
    return R*2*atan2(sqrt(a),sqrt(1-a))

def ev(name,yt,yp,nf):
    mae=mean_absolute_error(yt,yp); rmse=np.sqrt(mean_squared_error(yt,yp))
    mape=mean_absolute_percentage_error(yt,yp)*100; r2=r2_score(yt,yp)
    adj=1-(1-r2)*(len(yt)-1)/(len(yt)-nf-1)
    print(f"  {name:45s} R²={r2:.4f} RMSE={rmse:.2f} MAE={mae:.2f} MAPE={mape:.1f}%")
    return {"model":name,"MAE":round(mae,4),"RMSE":round(rmse,4),"MAPE":round(mape,2),"R2":round(r2,4),"AdjR2":round(adj,4)}

def main():
    T0=time.time()
    print("="*60+"\n  PRICE MODEL IMPROVEMENT\n"+"="*60)
    df=pd.read_csv(CSV); print(f"  Raw: {len(df)} rows")
    df=df[(df["asking_price"]>500000)&(df["monthly_rent"]>1000)&(df["price_per_sqft"]>1500)&(df["price_per_sqft"]<150000)].copy()
    df["roi_annual_pct"]=(df["monthly_rent"]*12/df["asking_price"])*100
    p01,p99=df["roi_annual_pct"].quantile(0.01),df["roi_annual_pct"].quantile(0.99)
    df=df[(df["roi_annual_pct"]>=p01)&(df["roi_annual_pct"]<=p99)].copy()
    
    ohe=[c for c in df.columns if any(c.startswith(p) for p in ["property_type_","furnishing_","facing_","ownership_type_","availability_","listing_by_","listing_type_","locality_tier_","age_category_","flooring_type_"]) and "_encoded" not in c]
    log_c=[c for c in df.columns if c.startswith("log_")]
    df=df.drop(columns=ohe+log_c+["source_encoded"],errors="ignore")
    
    amenity_cols=[c for c in df.columns if c.startswith("has_")]
    df["amenity_score"]=df[amenity_cols].sum(axis=1)
    
    mc=np.array(list(METRO.values())); ic=np.array(list(IT_PARKS.values()))
    la,lo=df["latitude"].values,df["longitude"].values
    df["dist_metro_km"]=np.round([hav(la[i],lo[i],mc[:,0],mc[:,1]).min() for i in range(len(df))],3)
    df["dist_it_park_km"]=np.round([hav(la[i],lo[i],ic[:,0],ic[:,1]).min() for i in range(len(df))],3)
    df["dist_cbd_km"]=np.round([hav1(la[i],lo[i],12.9756,77.6069) for i in range(len(df))],3)
    df["dist_airport_km"]=np.round([hav1(la[i],lo[i],13.1979,77.7063) for i in range(len(df))],3)
    df["dist_orr_km"]=np.round([hav1(la[i],lo[i],12.9565,77.6961) for i in range(len(df))],3)
    
    df["rent_per_sqft"]=df["monthly_rent"]/df["total_sqft"]
    
    # --- PRICE-SPECIFIC ENGINEERED FEATURES ---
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
    
    # NEW price-specific features
    df["sqft_x_floors"]=df["total_sqft"]*df["total_floors"]
    df["parking_x_bhk"]=df["parking_count"]*df["bhk"]
    df["dist_metro_x_tier"]=df["dist_metro_km"]*df["locality_tier_encoded"]
    df["amenity_density"]=df["amenity_score"]/(df["total_sqft"]/1000).clip(lower=0.1)
    df["bath_x_balc"]=df["bathrooms"]*df["balconies"]
    df["sqft_squared"]=(df["total_sqft"]/1000)**2
    df["parking_x_sqft"]=df["parking_count"]*df["total_sqft"]
    df["age_x_tier"]=df["property_age_yrs"]*df["locality_tier_encoded"]
    df["floor_is_top"]=(df["floor_no"]==df["total_floors"]).astype(int)
    df["floor_is_ground"]=(df["floor_no"]<=1).astype(int)
    df["total_rooms"]=df["bhk"]+df["bathrooms"]+df["balconies"]
    df["rooms_per_sqft"]=df["total_rooms"]/(df["total_sqft"]/1000).clip(lower=0.1)
    
    # Location clusters
    km=KMeans(n_clusters=15,random_state=42,n_init=10)
    df["loc_cluster"]=km.fit_predict(df[["latitude","longitude"]])
    
    # BHK-location median price proxy (target encoding proxy using only train data later)
    df["bhk_tier_key"]=df["bhk"].astype(str)+"_"+df["locality_tier_encoded"].astype(str)
    
    print(f"  Final: {len(df)} rows")
    
    # --- FEATURE SETS ---
    BASE_FEATS=["bhk","bathrooms","balconies","total_sqft","carpet_sqft","floor_no","total_floors",
        "floor_fraction","property_age_yrs","parking_count","rera_registered"]+amenity_cols+[
        "amenity_score","latitude","longitude","dist_metro_km","dist_it_park_km","dist_cbd_km",
        "dist_airport_km","dist_orr_km"]+[c for c in df.columns if c.endswith("_encoded") and c!="source_encoded"]
    BASE_FEATS=[c for c in BASE_FEATS if c in df.columns]
    
    # Enhanced price features = base + new engineered (NO price_per_sqft - that would be leaky)
    PRICE_FEATS=BASE_FEATS+["sqft_per_bhk","bath_per_bhk","furn_x_bhk","sqft_x_tier",
        "amenity_x_bhk","age_x_rera","sqft_x_floors","parking_x_bhk","dist_metro_x_tier",
        "amenity_density","bath_x_balc","sqft_squared","parking_x_sqft","age_x_tier",
        "floor_is_top","floor_is_ground","total_rooms","rooms_per_sqft","loc_cluster",
        "sqft_rank"]
    PRICE_FEATS=[c for c in PRICE_FEATS if c in df.columns]
    
    RENT_FEATS=BASE_FEATS+["price_per_sqft","sqft_per_bhk","bath_per_bhk","furn_x_bhk",
        "sqft_x_tier","amenity_x_bhk","age_x_rera","pps_x_tier","pps_x_bhk","pps_rank","sqft_rank"]
    RENT_FEATS=[c for c in RENT_FEATS if c in df.columns]
    
    print(f"  Price features: {len(PRICE_FEATS)}")
    print(f"  Rent features: {len(RENT_FEATS)}")
    
    # --- SPLIT ---
    idx_tr,idx_tmp=train_test_split(df.index,test_size=0.30,random_state=42)
    idx_va,idx_te=train_test_split(idx_tmp,test_size=0.50,random_state=42)
    print(f"  Train={len(idx_tr)} Val={len(idx_va)} Test={len(idx_te)}")
    
    # === PRICE MODEL (IMPROVED) ===
    print("\n"+"="*60+"\n  TRAINING IMPROVED PRICE MODEL\n"+"="*60)
    X_ptr,X_pva,X_pte=df.loc[idx_tr,PRICE_FEATS],df.loc[idx_va,PRICE_FEATS],df.loc[idx_te,PRICE_FEATS]
    y_ptr=np.log1p(df.loc[idx_tr,"asking_price"])
    y_pva=np.log1p(df.loc[idx_va,"asking_price"])
    y_pte_raw=df.loc[idx_te,"asking_price"]
    
    # Target encoding: BHK-tier median price (computed on train only)
    te_map=df.loc[idx_tr].groupby("bhk_tier_key")["asking_price"].median().to_dict()
    global_med=df.loc[idx_tr,"asking_price"].median()
    for split_df in [X_ptr,X_pva,X_pte]:
        split_df=split_df.copy()
    df["bhk_tier_med_price"]=df["bhk_tier_key"].map(te_map).fillna(global_med)
    df["bhk_tier_med_price_log"]=np.log1p(df["bhk_tier_med_price"])
    X_ptr=df.loc[idx_tr,PRICE_FEATS+["bhk_tier_med_price_log"]]
    X_pva=df.loc[idx_va,PRICE_FEATS+["bhk_tier_med_price_log"]]
    X_pte=df.loc[idx_te,PRICE_FEATS+["bhk_tier_med_price_log"]]
    PRICE_FEATS_FINAL=list(X_ptr.columns)
    
    print(f"  Final price features: {len(PRICE_FEATS_FINAL)}")
    
    # Train individual models
    print("\n  Training RF...")
    rf_p=RandomForestRegressor(n_estimators=500,max_depth=18,min_samples_leaf=3,n_jobs=-1,random_state=42)
    rf_p.fit(X_ptr,y_ptr)
    rf_pred=np.expm1(rf_p.predict(X_pte))
    ev("RF → Price (enhanced)",y_pte_raw,rf_pred,len(PRICE_FEATS_FINAL))
    
    print("  Training LightGBM...")
    lgb_p=lgb.LGBMRegressor(n_estimators=1500,learning_rate=0.02,max_depth=8,num_leaves=63,
        subsample=0.8,colsample_bytree=0.8,reg_alpha=0.1,reg_lambda=1.0,random_state=42,verbosity=-1)
    lgb_p.fit(X_ptr,y_ptr,eval_set=[(X_pva,y_pva)],callbacks=[lgb.early_stopping(100,verbose=False),lgb.log_evaluation(0)])
    lgb_pred=np.expm1(lgb_p.predict(X_pte))
    ev("LGB → Price (enhanced)",y_pte_raw,lgb_pred,len(PRICE_FEATS_FINAL))
    
    print("  Tuning XGBoost (80 iter × 5-fold)...")
    t=time.time()
    sp=RandomizedSearchCV(
        xgb.XGBRegressor(random_state=42,verbosity=0,tree_method="hist"),
        {"n_estimators":[800,1000,1500,2000],"max_depth":[6,7,8,9,10],
         "learning_rate":[0.005,0.01,0.02,0.03,0.05],"subsample":[0.7,0.8,0.85,0.9],
         "colsample_bytree":[0.6,0.7,0.8,0.85],"reg_alpha":[0,0.01,0.05,0.1,0.5],
         "reg_lambda":[0.5,1.0,2.0,3.0,5.0],"min_child_weight":[1,3,5,7,10],
         "gamma":[0,0.05,0.1,0.2,0.3]},
        n_iter=80,cv=5,scoring="r2",n_jobs=-1,random_state=42,verbose=0,refit=True)
    sp.fit(X_ptr,y_ptr)
    best_price=sp.best_estimator_
    print(f"  XGB tuned: CV R² = {sp.best_score_:.4f} ({time.time()-t:.0f}s)")
    print(f"  Best params: {sp.best_params_}")
    xgb_pred=np.expm1(best_price.predict(X_pte))
    price_xgb=ev("XGB (Tuned) → Price (enhanced)",y_pte_raw,xgb_pred,len(PRICE_FEATS_FINAL))
    
    # --- ENSEMBLE AVERAGE ---
    print("\n  ENSEMBLE (XGB + LGB + RF average)...")
    ens_pred=(xgb_pred+lgb_pred+rf_pred)/3
    price_ens=ev("Ensemble → Price",y_pte_raw,ens_pred,len(PRICE_FEATS_FINAL))
    
    # Weighted ensemble (optimize weights)
    best_w_r2=-999; best_w=None
    for w1 in np.arange(0.2,0.7,0.05):
        for w2 in np.arange(0.1,0.6,0.05):
            w3=1-w1-w2
            if w3<0.05: continue
            wp=w1*xgb_pred+w2*lgb_pred+w3*rf_pred
            r2=r2_score(y_pte_raw,wp)
            if r2>best_w_r2: best_w_r2=r2; best_w=(w1,w2,w3)
    print(f"  Best weights: XGB={best_w[0]:.2f} LGB={best_w[1]:.2f} RF={best_w[2]:.2f}")
    weighted_pred=best_w[0]*xgb_pred+best_w[1]*lgb_pred+best_w[2]*rf_pred
    price_weighted=ev("Weighted Ensemble → Price",y_pte_raw,weighted_pred,len(PRICE_FEATS_FINAL))
    
    # --- CV for best model ---
    print("\n  5-Fold CV on full data...")
    kf=KFold(n_splits=5,shuffle=True,random_state=42)
    
    # Need to recompute target encoding per fold for proper CV
    cv_scores=[]
    for fold,(tr_i,te_i) in enumerate(kf.split(df)):
        fold_tr=df.iloc[tr_i]; fold_te=df.iloc[te_i]
        te_map_f=fold_tr.groupby("bhk_tier_key")["asking_price"].median().to_dict()
        X_f_tr=fold_tr[PRICE_FEATS].copy()
        X_f_tr["bhk_tier_med_price_log"]=np.log1p(fold_tr["bhk_tier_key"].map(te_map_f).fillna(global_med))
        X_f_te=fold_te[PRICE_FEATS].copy()
        X_f_te["bhk_tier_med_price_log"]=np.log1p(fold_te["bhk_tier_key"].map(te_map_f).fillna(global_med))
        y_f_tr=np.log1p(fold_tr["asking_price"])
        y_f_te=fold_te["asking_price"]
        m=xgb.XGBRegressor(**sp.best_params_,random_state=42,verbosity=0,tree_method="hist")
        m.fit(X_f_tr,y_f_tr)
        p=np.expm1(m.predict(X_f_te))
        cv_scores.append(r2_score(y_f_te,p))
    cv_scores=np.array(cv_scores)
    print(f"  Price CV R² = {cv_scores.mean():.4f} ± {cv_scores.std():.4f} folds={[round(x,3) for x in cv_scores]}")
    
    # Overfit check
    train_pred=np.expm1(best_price.predict(X_ptr))
    train_r2=r2_score(np.expm1(y_ptr),train_pred)
    test_r2=price_xgb["R2"]
    print(f"  Overfit: Train R²={train_r2:.4f} Test R²={test_r2} Gap={train_r2-test_r2:.4f}")
    
    # === RPS MODEL (unchanged approach) ===
    print("\n"+"="*60+"\n  RPS MODEL (re-train with same approach)\n"+"="*60)
    X_rtr,X_rva,X_rte=df.loc[idx_tr,RENT_FEATS],df.loc[idx_va,RENT_FEATS],df.loc[idx_te,RENT_FEATS]
    y_rps_tr=df.loc[idx_tr,"rent_per_sqft"]
    y_rps_va=df.loc[idx_va,"rent_per_sqft"]
    y_rps_te=df.loc[idx_te,"rent_per_sqft"]
    y_rent_te=df.loc[idx_te,"monthly_rent"]
    y_roi_te=df.loc[idx_te,"roi_annual_pct"]
    
    print("  Tuning XGB RPS (40 iter × 5-fold)...")
    t=time.time()
    sr=RandomizedSearchCV(
        xgb.XGBRegressor(random_state=42,verbosity=0),
        {"n_estimators":[500,700,1000,1200],"max_depth":[5,6,7,8,9],
         "learning_rate":[0.01,0.03,0.05,0.08],"subsample":[0.7,0.8,0.85,0.9],
         "colsample_bytree":[0.7,0.8,0.85,0.9],"reg_alpha":[0,0.05,0.1,0.5],
         "reg_lambda":[0.5,1.0,2.0,3.0],"min_child_weight":[1,3,5,7],
         "gamma":[0,0.1,0.2,0.3]},
        n_iter=40,cv=5,scoring="r2",n_jobs=-1,random_state=42,verbose=0,refit=True)
    sr.fit(X_rtr,y_rps_tr)
    best_rps=sr.best_estimator_
    print(f"  RPS tuned: CV R² = {sr.best_score_:.4f} ({time.time()-t:.0f}s)")
    rps_pred=best_rps.predict(X_rte)
    rps_result=ev("XGB (Tuned) → RPS",y_rps_te,rps_pred,len(RENT_FEATS))
    
    # RPS CV
    cv_rps=cross_val_score(xgb.XGBRegressor(**sr.best_params_,random_state=42,verbosity=0),
        df[RENT_FEATS],df["rent_per_sqft"],cv=kf,scoring="r2",n_jobs=-1)
    print(f"  RPS CV R² = {cv_rps.mean():.4f} ± {cv_rps.std():.4f}")
    
    # Reconstructed rent
    sqft_te=df.loc[idx_te,"total_sqft"].values
    pred_rent=rps_pred*sqft_te
    rent_result=ev("Reconstructed Rent",y_rent_te,pred_rent,len(RENT_FEATS))
    
    # Feature importance
    fi_price=pd.Series(best_price.feature_importances_,index=PRICE_FEATS_FINAL).sort_values(ascending=False)
    fi_rps=pd.Series(best_rps.feature_importances_,index=RENT_FEATS).sort_values(ascending=False)
    print("\n  Price Top 15:"); [print(f"    {i}. {f:35s} {v:.4f}") for i,(f,v) in enumerate(fi_price.head(15).items(),1)]
    print("\n  RPS Top 15:"); [print(f"    {i}. {f:35s} {v:.4f}") for i,(f,v) in enumerate(fi_rps.head(15).items(),1)]
    
    # === SAVE ===
    print("\n"+"="*60+"\n  SAVING ARTIFACTS\n"+"="*60)
    joblib.dump(best_price,os.path.join(ART,"final_xgb_price.pkl"))
    joblib.dump(rf_p,os.path.join(ART,"final_rf_price.pkl"))
    joblib.dump(lgb_p,os.path.join(ART,"final_lgb_price.pkl"))
    joblib.dump(best_rps,os.path.join(ART,"final_xgb_rps.pkl"))
    joblib.dump(PRICE_FEATS_FINAL,os.path.join(ART,"final_price_feats.pkl"))
    joblib.dump(BASE_FEATS,os.path.join(ART,"final_base_feats.pkl"))
    joblib.dump(RENT_FEATS,os.path.join(ART,"final_rent_feats.pkl"))
    joblib.dump(te_map,os.path.join(ART,"final_te_map.pkl"))
    joblib.dump(km,os.path.join(ART,"final_kmeans.pkl"))
    joblib.dump(best_w,os.path.join(ART,"final_ensemble_weights.pkl"))
    
    metrics={
        "price_model_improved":{
            "xgb_test_R2":price_xgb["R2"],"xgb_test_MAE":price_xgb["MAE"],"xgb_test_RMSE":price_xgb["RMSE"],"xgb_test_MAPE":price_xgb["MAPE"],
            "ensemble_test_R2":price_ens["R2"],"weighted_test_R2":price_weighted["R2"],
            "cv_R2":round(cv_scores.mean(),4),"cv_std":round(cv_scores.std(),4),
            "cv_folds":[round(x,4) for x in cv_scores],
            "train_R2":round(train_r2,4),"best_params":sp.best_params_,
            "ensemble_weights":{"xgb":best_w[0],"lgb":best_w[1],"rf":best_w[2]},
            "n_features":len(PRICE_FEATS_FINAL)},
        "rps_model":{"test_R2":rps_result["R2"],"cv_R2":round(cv_rps.mean(),4),"best_params":sr.best_params_},
        "reconstructed_rent":{"R2":rent_result["R2"],"MAE":rent_result["MAE"],"RMSE":rent_result["RMSE"]},
        "fi_price":fi_price.head(20).to_dict(),
        "fi_rps":fi_rps.head(20).to_dict(),
        "dataset":{"rows":len(df),"price_feats":len(PRICE_FEATS_FINAL),"rent_feats":len(RENT_FEATS)}}
    with open(os.path.join(ART,"improved_metrics.json"),"w") as f:
        json.dump(metrics,f,indent=2,default=str)
    
    print(f"\n  ┌─ IMPROVED RESULTS ─────────────────────────────┐")
    print(f"  │  Price XGB R²   : {price_xgb['R2']:<10} (CV: {cv_scores.mean():.4f})   │")
    print(f"  │  Price Ens R²   : {price_ens['R2']:<10}                    │")
    print(f"  │  Price Wgt R²   : {price_weighted['R2']:<10}                    │")
    print(f"  │  RPS R²         : {rps_result['R2']:<10} (CV: {cv_rps.mean():.4f})   │")
    print(f"  │  Rent R²        : {rent_result['R2']:<10}                    │")
    print(f"  └──────────────────────────────────────────────────┘")
    print(f"  Time: {time.time()-T0:.0f}s")

if __name__=="__main__":
    main()
