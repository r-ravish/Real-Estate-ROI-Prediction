"""
05_price_v2.py - More aggressive price improvement using stacking + quantile features
"""
import os, time, json, warnings, joblib
import numpy as np
import pandas as pd
from math import radians, sin, cos, sqrt, atan2
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, StackingRegressor, ExtraTreesRegressor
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
    print("="*60+"\n  PRICE MODEL V2 - STACKING APPROACH\n"+"="*60)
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
    df["parking_x_bhk"]=df["parking_count"]*df["bhk"]
    df["parking_x_sqft"]=df["parking_count"]*df["total_sqft"]
    df["total_rooms"]=df["bhk"]+df["bathrooms"]+df["balconies"]
    df["sqft_squared"]=(df["total_sqft"]/1000)**2
    df["amenity_density"]=df["amenity_score"]/(df["total_sqft"]/1000).clip(lower=0.1)
    df["bath_x_balc"]=df["bathrooms"]*df["balconies"]
    df["floor_is_top"]=(df["floor_no"]==df["total_floors"]).astype(int)
    df["age_x_tier"]=df["property_age_yrs"]*df["locality_tier_encoded"]
    df["rooms_per_sqft"]=df["total_rooms"]/(df["total_sqft"]/1000).clip(lower=0.1)
    df["dist_metro_x_tier"]=df["dist_metro_km"]*df["locality_tier_encoded"]
    
    # Location clusters
    km=KMeans(n_clusters=20,random_state=42,n_init=10)
    df["loc_cluster"]=km.fit_predict(df[["latitude","longitude"]])
    
    df["bhk_tier_key"]=df["bhk"].astype(str)+"_"+df["locality_tier_encoded"].astype(str)
    
    print(f"  Final: {len(df)} rows")
    
    # Feature sets
    BASE_FEATS=["bhk","bathrooms","balconies","total_sqft","carpet_sqft","floor_no","total_floors",
        "floor_fraction","property_age_yrs","parking_count","rera_registered"]+amenity_cols+[
        "amenity_score","latitude","longitude","dist_metro_km","dist_it_park_km","dist_cbd_km",
        "dist_airport_km","dist_orr_km"]+[c for c in df.columns if c.endswith("_encoded") and c!="source_encoded"]
    BASE_FEATS=[c for c in BASE_FEATS if c in df.columns]
    
    PRICE_FEATS=BASE_FEATS+["sqft_per_bhk","bath_per_bhk","furn_x_bhk","sqft_x_tier",
        "amenity_x_bhk","age_x_rera","sqft_x_floors","parking_x_bhk","parking_x_sqft",
        "total_rooms","sqft_squared","amenity_density","bath_x_balc","floor_is_top",
        "age_x_tier","rooms_per_sqft","dist_metro_x_tier","loc_cluster","sqft_rank"]
    PRICE_FEATS=[c for c in PRICE_FEATS if c in df.columns]
    
    RENT_FEATS=BASE_FEATS+["price_per_sqft","sqft_per_bhk","bath_per_bhk","furn_x_bhk",
        "sqft_x_tier","amenity_x_bhk","age_x_rera","pps_x_tier","pps_x_bhk","pps_rank","sqft_rank"]
    RENT_FEATS=[c for c in RENT_FEATS if c in df.columns]
    
    # Split
    idx_tr,idx_tmp=train_test_split(df.index,test_size=0.30,random_state=42)
    idx_va,idx_te=train_test_split(idx_tmp,test_size=0.50,random_state=42)
    
    # Target encoding on train
    te_map=df.loc[idx_tr].groupby("bhk_tier_key")["asking_price"].median().to_dict()
    global_med=df.loc[idx_tr,"asking_price"].median()
    df["bhk_tier_med"]=np.log1p(df["bhk_tier_key"].map(te_map).fillna(global_med))
    
    # Cluster-based median price
    cl_map=df.loc[idx_tr].groupby("loc_cluster")["asking_price"].median().to_dict()
    df["cluster_med"]=np.log1p(df["loc_cluster"].map(cl_map).fillna(global_med))
    
    PRICE_FEATS_FINAL=PRICE_FEATS+["bhk_tier_med","cluster_med"]
    
    print(f"  Price features: {len(PRICE_FEATS_FINAL)}, Rent features: {len(RENT_FEATS)}")
    
    X_ptr=df.loc[idx_tr,PRICE_FEATS_FINAL]; X_pva=df.loc[idx_va,PRICE_FEATS_FINAL]; X_pte=df.loc[idx_te,PRICE_FEATS_FINAL]
    y_ptr=np.log1p(df.loc[idx_tr,"asking_price"])
    y_pva=np.log1p(df.loc[idx_va,"asking_price"])
    y_pte_raw=df.loc[idx_te,"asking_price"]
    
    # === STACKED ENSEMBLE FOR PRICE ===
    print("\n  Training STACKED ENSEMBLE for price...")
    t=time.time()
    
    estimators=[
        ("xgb",xgb.XGBRegressor(n_estimators=1500,max_depth=7,learning_rate=0.01,subsample=0.85,
            colsample_bytree=0.7,reg_alpha=0.1,reg_lambda=1.0,gamma=0.2,random_state=42,verbosity=0,tree_method="hist")),
        ("lgb",lgb.LGBMRegressor(n_estimators=1500,max_depth=8,learning_rate=0.02,num_leaves=63,
            subsample=0.8,colsample_bytree=0.8,reg_alpha=0.1,reg_lambda=1.0,random_state=42,verbosity=-1)),
        ("rf",RandomForestRegressor(n_estimators=500,max_depth=18,min_samples_leaf=3,n_jobs=-1,random_state=42)),
        ("et",ExtraTreesRegressor(n_estimators=500,max_depth=18,min_samples_leaf=3,n_jobs=-1,random_state=42)),
        ("gbr",GradientBoostingRegressor(n_estimators=500,max_depth=6,learning_rate=0.03,
            subsample=0.85,random_state=42)),
    ]
    
    stack_price=StackingRegressor(estimators=estimators,final_estimator=Ridge(alpha=1.0),cv=5,n_jobs=-1)
    stack_price.fit(X_ptr,y_ptr)
    stack_pred=np.expm1(stack_price.predict(X_pte))
    stack_result=ev("Stacked Price (5 models)",y_pte_raw,stack_pred,len(PRICE_FEATS_FINAL))
    print(f"  Stacking time: {time.time()-t:.0f}s")
    
    # Also get individual model results
    for name,model in estimators:
        model.fit(X_ptr,y_ptr)
        p=np.expm1(model.predict(X_pte))
        ev(f"  {name} individual",y_pte_raw,p,len(PRICE_FEATS_FINAL))
    
    # === CV ===
    print("\n  5-Fold CV (stacked)...")
    kf=KFold(n_splits=5,shuffle=True,random_state=42)
    cv_scores=[]
    for fold,(tr_i,te_i) in enumerate(kf.split(df)):
        fold_tr=df.iloc[tr_i]; fold_te=df.iloc[te_i]
        te_f=fold_tr.groupby("bhk_tier_key")["asking_price"].median().to_dict()
        cl_f=fold_tr.groupby("loc_cluster")["asking_price"].median().to_dict()
        gm=fold_tr["asking_price"].median()
        X_f_tr=fold_tr[PRICE_FEATS].copy()
        X_f_tr["bhk_tier_med"]=np.log1p(fold_tr["bhk_tier_key"].map(te_f).fillna(gm))
        X_f_tr["cluster_med"]=np.log1p(fold_tr["loc_cluster"].map(cl_f).fillna(gm))
        X_f_te=fold_te[PRICE_FEATS].copy()
        X_f_te["bhk_tier_med"]=np.log1p(fold_te["bhk_tier_key"].map(te_f).fillna(gm))
        X_f_te["cluster_med"]=np.log1p(fold_te["loc_cluster"].map(cl_f).fillna(gm))
        y_f_tr=np.log1p(fold_tr["asking_price"])
        y_f_te=fold_te["asking_price"]
        st=StackingRegressor(estimators=estimators,final_estimator=Ridge(alpha=1.0),cv=3,n_jobs=-1)
        st.fit(X_f_tr,y_f_tr)
        p=np.expm1(st.predict(X_f_te))
        s=r2_score(y_f_te,p)
        cv_scores.append(s)
        print(f"    Fold {fold+1}: R²={s:.4f}")
    cv_scores=np.array(cv_scores)
    print(f"  Price Stacked CV R² = {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    
    # Overfit check
    train_pred=np.expm1(stack_price.predict(X_ptr))
    train_r2=r2_score(np.expm1(y_ptr),train_pred)
    print(f"  Overfit: Train R²={train_r2:.4f} Test R²={stack_result['R2']} Gap={train_r2-stack_result['R2']:.4f}")
    
    # === RPS MODEL ===
    print("\n"+"="*60+"\n  RPS MODEL\n"+"="*60)
    X_rtr=df.loc[idx_tr,RENT_FEATS]; X_rva=df.loc[idx_va,RENT_FEATS]; X_rte=df.loc[idx_te,RENT_FEATS]
    y_rps_tr=df.loc[idx_tr,"rent_per_sqft"]; y_rps_te=df.loc[idx_te,"rent_per_sqft"]
    y_rent_te=df.loc[idx_te,"monthly_rent"]
    
    best_rps=xgb.XGBRegressor(n_estimators=1000,max_depth=7,learning_rate=0.01,subsample=0.85,
        colsample_bytree=0.8,reg_alpha=0.1,reg_lambda=3.0,min_child_weight=5,random_state=42,verbosity=0)
    best_rps.fit(X_rtr,y_rps_tr)
    rps_pred=best_rps.predict(X_rte)
    rps_result=ev("XGB → RPS",y_rps_te,rps_pred,len(RENT_FEATS))
    
    cv_rps=cross_val_score(xgb.XGBRegressor(n_estimators=1000,max_depth=7,learning_rate=0.01,
        subsample=0.85,colsample_bytree=0.8,reg_alpha=0.1,reg_lambda=3.0,min_child_weight=5,
        random_state=42,verbosity=0),df[RENT_FEATS],df["rent_per_sqft"],cv=kf,scoring="r2",n_jobs=-1)
    print(f"  RPS CV R² = {cv_rps.mean():.4f} ± {cv_rps.std():.4f}")
    
    pred_rent=rps_pred*df.loc[idx_te,"total_sqft"].values
    rent_result=ev("Reconstructed Rent",y_rent_te,pred_rent,len(RENT_FEATS))
    
    # Feature importance
    fi_price={}
    for name,model in stack_price.named_estimators_.items():
        if hasattr(model,"feature_importances_"):
            fi=pd.Series(model.feature_importances_,index=PRICE_FEATS_FINAL)
            for f,v in fi.items(): fi_price[f]=fi_price.get(f,0)+v
    fi_price=pd.Series(fi_price).sort_values(ascending=False)
    fi_price=fi_price/fi_price.sum()
    
    fi_rps=pd.Series(best_rps.feature_importances_,index=RENT_FEATS).sort_values(ascending=False)
    
    print("\n  Price Top 15:"); [print(f"    {i}. {f:35s} {v:.4f}") for i,(f,v) in enumerate(fi_price.head(15).items(),1)]
    
    # === SAVE ===
    print("\n"+"="*60+"\n  SAVING\n"+"="*60)
    joblib.dump(stack_price,os.path.join(ART,"final_stacked_price.pkl"))
    joblib.dump(best_rps,os.path.join(ART,"final_xgb_rps.pkl"))
    joblib.dump(PRICE_FEATS_FINAL,os.path.join(ART,"final_price_feats.pkl"))
    joblib.dump(BASE_FEATS,os.path.join(ART,"final_base_feats.pkl"))
    joblib.dump(RENT_FEATS,os.path.join(ART,"final_rent_feats.pkl"))
    joblib.dump(te_map,os.path.join(ART,"final_te_map.pkl"))
    joblib.dump(cl_map,os.path.join(ART,"final_cl_map.pkl"))
    joblib.dump(km,os.path.join(ART,"final_kmeans.pkl"))
    joblib.dump(global_med,os.path.join(ART,"final_global_med.pkl"))
    
    metrics={
        "price_model":{"test_R2":stack_result["R2"],"test_MAE":stack_result["MAE"],
            "test_RMSE":stack_result["RMSE"],"test_MAPE":stack_result["MAPE"],
            "cv_R2":round(cv_scores.mean(),4),"cv_std":round(cv_scores.std(),4),
            "cv_folds":[round(x,4) for x in cv_scores],"train_R2":round(train_r2,4),
            "n_features":len(PRICE_FEATS_FINAL),"approach":"5-model stacking"},
        "rps_model":{"test_R2":rps_result["R2"],"cv_R2":round(cv_rps.mean(),4)},
        "rent_model":{"R2":rent_result["R2"],"MAE":rent_result["MAE"]},
        "fi_price":fi_price.head(20).to_dict(),
        "fi_rps":fi_rps.head(20).to_dict(),
        "dataset":{"rows":len(df),"price_feats":len(PRICE_FEATS_FINAL),"rent_feats":len(RENT_FEATS)}}
    with open(os.path.join(ART,"improved_metrics_v2.json"),"w") as f:
        json.dump(metrics,f,indent=2,default=str)
    
    print(f"\n  ┌─ V2 RESULTS ──────────────────────────────────┐")
    print(f"  │  Price Stacked R² : {stack_result['R2']:<10} (CV: {cv_scores.mean():.4f})  │")
    print(f"  │  Price MAPE       : {stack_result['MAPE']}%                     │")
    print(f"  │  RPS R²           : {rps_result['R2']:<10} (CV: {cv_rps.mean():.4f})  │")
    print(f"  │  Rent R²          : {rent_result['R2']:<10}                     │")
    print(f"  └─────────────────────────────────────────────────┘")
    print(f"  Time: {time.time()-T0:.0f}s")

if __name__=="__main__":
    main()
