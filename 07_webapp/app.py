"""
Flask backend for Bangalore Real Estate ROI Predictor
"""
import os, sys, json, joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
from math import radians, sin, cos, sqrt, atan2

app = Flask(__name__)
CORS(app)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ART = os.path.join(ROOT, "06_model_training", "artifacts")

# Load models
print("Loading models...")
price_model = joblib.load(os.path.join(ART, "final_stacked_price.pkl"))
rps_model = joblib.load(os.path.join(ART, "final_xgb_rps.pkl"))
price_feats = joblib.load(os.path.join(ART, "final_price_feats.pkl"))
rent_feats = joblib.load(os.path.join(ART, "final_rent_feats.pkl"))
te_map = joblib.load(os.path.join(ART, "final_te_map.pkl"))
cl_map = joblib.load(os.path.join(ART, "final_cl_map.pkl"))
kmeans = joblib.load(os.path.join(ART, "final_kmeans.pkl"))
global_med = joblib.load(os.path.join(ART, "final_global_med.pkl"))
metrics = json.load(open(os.path.join(ART, "improved_metrics_v2.json")))
print("Models loaded!")

METRO = {"MG Road":(12.9756,77.6069),"Indiranagar":(12.9784,77.6408),"Whitefield":(12.9857,77.7478),
    "Byappanahalli":(12.9988,77.6388),"Yeshwanthpur":(13.0275,77.5430),"Hebbal":(13.0351,77.5974),
    "Nagasandra":(13.0498,77.5145),"Yelahanka":(13.1000,77.5960),"Silk Board":(12.9177,77.6228),
    "HSR Layout":(12.9116,77.6474),"Bommanahalli":(12.8916,77.6414),"Electronic City":(12.8456,77.6603),
    "Kengeri":(12.9088,77.4820),"Mysuru Road":(12.9580,77.5228),"Rajajinagar":(12.9947,77.5548),
    "Majestic":(12.9767,77.5713),"Vijayanagar":(12.9715,77.5261)}
IT_PARKS = {"ITPL":(12.9849,77.7480),"Manyata":(13.0475,77.6202),"EC":(12.8399,77.6770),
    "Bagmane":(12.9600,77.6432),"Prestige":(12.9130,77.6874),"RMZ":(12.9171,77.6871),"Embassy":(13.0513,77.6215)}

LOCATIONS = {
    "Whitefield": (12.9698, 77.7500, 1),
    "Electronic City": (12.8456, 77.6603, 2),
    "Koramangala": (12.9352, 77.6245, 0),
    "Indiranagar": (12.9784, 77.6408, 0),
    "HSR Layout": (12.9116, 77.6474, 1),
    "Marathahalli": (12.9591, 77.7019, 1),
    "Sarjapur Road": (12.9107, 77.6871, 1),
    "Hebbal": (13.0351, 77.5974, 1),
    "Yelahanka": (13.1000, 77.5960, 2),
    "JP Nagar": (12.9063, 77.5857, 1),
    "Bannerghatta Road": (12.8877, 77.5963, 1),
    "Rajajinagar": (12.9947, 77.5548, 1),
    "Jayanagar": (12.9299, 77.5838, 0),
    "Hennur": (13.0453, 77.6384, 2),
    "Thanisandra": (13.0592, 77.6368, 2),
    "Devanahalli": (13.2467, 77.7117, 3),
    "Kanakapura Road": (12.8700, 77.5500, 2),
    "Banashankari": (12.9255, 77.5468, 1),
    "Basavanagudi": (12.9430, 77.5740, 0),
    "Malleshwaram": (13.0035, 77.5705, 0),
    "KR Puram": (13.0077, 77.6969, 2),
    "Bommanahalli": (12.8916, 77.6414, 2),
    "Yeshwanthpur": (13.0275, 77.5430, 1),
    "Bellandur": (12.9260, 77.6762, 1),
    "Varthur": (12.9372, 77.7440, 2),
}

def hav1(la1,lo1,la2,lo2):
    R=6371.0; a1,o1,a2,o2=map(radians,[la1,lo1,la2,lo2])
    a=sin((a2-a1)/2)**2+cos(a1)*cos(a2)*sin((o2-o1)/2)**2
    return R*2*atan2(sqrt(a),sqrt(1-a))

def compute_distances(lat, lon):
    mc = list(METRO.values())
    ic = list(IT_PARKS.values())
    dm = min(hav1(lat,lon,m[0],m[1]) for m in mc)
    di = min(hav1(lat,lon,i[0],i[1]) for i in ic)
    dc = hav1(lat,lon,12.9756,77.6069)
    da = hav1(lat,lon,13.1979,77.7063)
    do = hav1(lat,lon,12.9565,77.6961)
    return round(dm,3), round(di,3), round(dc,3), round(da,3), round(do,3)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/presentation")
def presentation():
    return render_template("presentation.html")

@app.route("/graphs")
def graphs():
    return render_template("graphs.html")

@app.route("/api/locations")
def get_locations():
    return jsonify(list(LOCATIONS.keys()))

@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        d = request.json
        bhk = int(d.get("bhk", 2))
        bathrooms = int(d.get("bathrooms", 2))
        balconies = int(d.get("balconies", 1))
        total_sqft = float(d.get("total_sqft", 1200))
        carpet_sqft = float(d.get("carpet_sqft", total_sqft * 0.8))
        floor_no = int(d.get("floor_no", 5))
        total_floors = int(d.get("total_floors", 14))
        property_age_yrs = float(d.get("property_age_yrs", 3))
        parking_count = int(d.get("parking_count", 1))
        rera_registered = int(d.get("rera_registered", 1))
        furnishing = int(d.get("furnishing", 1))  # 0=Furnished,1=Semi,2=Unfurnished
        property_type = int(d.get("property_type", 0))  # 0=Apartment
        facing = int(d.get("facing", 0))
        ownership_type = int(d.get("ownership_type", 0))
        availability = int(d.get("availability", 0))
        listing_by = int(d.get("listing_by", 0))
        listing_type = int(d.get("listing_type", 1))
        flooring_type = int(d.get("flooring_type", 2))
        price_per_sqft = float(d.get("price_per_sqft", 7500))

        location_name = d.get("location", "Whitefield")
        loc_data = LOCATIONS.get(location_name, (12.9698, 77.7500, 1))
        lat, lon, tier = loc_data[0], loc_data[1], loc_data[2]

        # Amenities
        amenities = d.get("amenities", {})
        has_gym = int(amenities.get("gym", 0))
        has_pool = int(amenities.get("pool", 0))
        has_clubhouse = int(amenities.get("clubhouse", 0))
        has_lift = int(amenities.get("lift", 1))
        has_power_backup = int(amenities.get("power_backup", 1))
        has_security = int(amenities.get("security", 1))
        has_park = int(amenities.get("park", 0))
        has_children_play = int(amenities.get("children_play", 0))
        has_visitor_parking = int(amenities.get("visitor_parking", 0))
        has_water_supply = int(amenities.get("water_supply", 1))
        has_intercom = int(amenities.get("intercom", 0))
        has_gas_pipeline = int(amenities.get("gas_pipeline", 0))
        has_rainwater_harvest = int(amenities.get("rainwater_harvest", 0))
        has_covered_parking = int(amenities.get("covered_parking", 0))

        amenity_score = sum([has_gym,has_pool,has_clubhouse,has_lift,has_power_backup,
            has_security,has_park,has_children_play,has_visitor_parking,has_water_supply,
            has_intercom,has_gas_pipeline,has_rainwater_harvest,has_covered_parking])

        dm, di, dc, da, do_ = compute_distances(lat, lon)
        floor_fraction = round(floor_no / max(total_floors, 1), 2)
        age_category = 0 if property_age_yrs < 5 else (2 if property_age_yrs > 15 else 1)

        # Build base row
        row = {
            "bhk": bhk, "bathrooms": bathrooms, "balconies": balconies,
            "total_sqft": total_sqft, "carpet_sqft": carpet_sqft,
            "floor_no": floor_no, "total_floors": total_floors,
            "floor_fraction": floor_fraction, "property_age_yrs": property_age_yrs,
            "parking_count": parking_count, "rera_registered": rera_registered,
            "has_gym": has_gym, "has_pool": has_pool, "has_clubhouse": has_clubhouse,
            "has_lift": has_lift, "has_power_backup": has_power_backup,
            "has_security": has_security, "has_park": has_park,
            "has_children_play": has_children_play, "has_visitor_parking": has_visitor_parking,
            "has_water_supply": has_water_supply, "has_intercom": has_intercom,
            "has_gas_pipeline": has_gas_pipeline, "has_rainwater_harvest": has_rainwater_harvest,
            "has_covered_parking": has_covered_parking,
            "amenity_score": amenity_score,
            "latitude": lat, "longitude": lon,
            "dist_metro_km": dm, "dist_it_park_km": di,
            "dist_cbd_km": dc, "dist_airport_km": da, "dist_orr_km": do_,
            "property_type_encoded": property_type,
            "furnishing_encoded": furnishing, "facing_encoded": facing,
            "ownership_type_encoded": ownership_type,
            "availability_encoded": availability,
            "listing_by_encoded": listing_by, "listing_type_encoded": listing_type,
            "locality_tier_encoded": tier,
            "age_category_encoded": age_category,
            "flooring_type_encoded": flooring_type,
            "price_per_sqft": price_per_sqft,
        }

        # Engineered features for PRICE
        bhk_c = max(bhk, 1)
        row["sqft_per_bhk"] = total_sqft / bhk_c
        row["bath_per_bhk"] = bathrooms / bhk_c
        row["furn_x_bhk"] = furnishing * bhk
        row["sqft_x_tier"] = total_sqft * tier
        row["amenity_x_bhk"] = amenity_score * bhk
        row["age_x_rera"] = property_age_yrs * rera_registered
        row["sqft_x_floors"] = total_sqft * total_floors
        row["parking_x_bhk"] = parking_count * bhk
        row["parking_x_sqft"] = parking_count * total_sqft
        row["total_rooms"] = bhk + bathrooms + balconies
        row["sqft_squared"] = (total_sqft / 1000) ** 2
        row["amenity_density"] = amenity_score / max(total_sqft / 1000, 0.1)
        row["bath_x_balc"] = bathrooms * balconies
        row["floor_is_top"] = 1 if floor_no == total_floors else 0
        row["age_x_tier"] = property_age_yrs * tier
        row["rooms_per_sqft"] = row["total_rooms"] / max(total_sqft / 1000, 0.1)
        row["dist_metro_x_tier"] = dm * tier
        row["loc_cluster"] = int(kmeans.predict([[lat, lon]])[0])
        row["sqft_rank"] = 0.5  # approximate median rank
        
        # New Engineered Features
        row["carpet_ratio"] = carpet_sqft / max(total_sqft, 1)
        row["bathroom_density"] = bathrooms / max(total_sqft / 1000, 0.1)
        row["luxury_score"] = amenity_score
        row["is_premium_tier"] = 1 if tier == 0 else 0
        row["log_total_sqft"] = np.log1p(total_sqft)
        row["sqft_x_dist_cbd"] = total_sqft * dc
        row["age_bucket"] = age_category
        row["dist_score"] = dm + di + dc + da + do_
        row["floor_ratio"] = floor_fraction
        row["rera_x_tier"] = rera_registered * tier
        row["bhk_sqft_deviation"] = total_sqft - (bhk * 600)
        row["tier_freq"] = 0.5
        row["cluster_freq"] = 0.5

        # Target encoding
        bhk_tier_key = f"{bhk}_{tier}"
        row["bhk_tier_med"] = np.log1p(te_map.get(bhk_tier_key, global_med))
        row["cluster_med"] = np.log1p(cl_map.get(row["loc_cluster"], global_med))

        # RPS engineered features
        row["pps_x_tier"] = price_per_sqft * tier
        row["pps_x_bhk"] = price_per_sqft * bhk
        row["pps_rank"] = 0.5  # approximate

        # Build DataFrames
        df_price = pd.DataFrame([row])[price_feats]
        df_rent = pd.DataFrame([row])[rent_feats]

        # Predict
        pred_price_log = price_model.predict(df_price)[0]
        pred_price = float(np.expm1(pred_price_log))
        pred_rps = float(rps_model.predict(df_rent)[0])
        pred_rent = pred_rps * total_sqft
        pred_roi = (pred_rent * 12 / pred_price) * 100 if pred_price > 0 else 0

        # Format
        def fmt_inr(v):
            if v >= 1e7: return f"₹{v/1e7:.2f} Cr"
            if v >= 1e5: return f"₹{v/1e5:.2f} L"
            return f"₹{v:,.0f}"

        return jsonify({
            "success": True,
            "predictions": {
                "price": round(pred_price),
                "price_formatted": fmt_inr(pred_price),
                "rent_per_sqft": round(pred_rps, 2),
                "monthly_rent": round(pred_rent),
                "monthly_rent_formatted": fmt_inr(pred_rent),
                "annual_roi": round(pred_roi, 2),
                "price_per_sqft_used": price_per_sqft,
            },
            "model_info": {
                "price_r2": metrics["price_model"]["test_R2"],
                "rps_r2": metrics["rps_model"]["test_R2"],
                "price_approach": "5-Model Stacked Ensemble",
            },
            "location_info": {
                "name": location_name,
                "lat": lat, "lon": lon,
                "tier_label": ["Prime","Established","Emerging","Suburban"][tier],
                "dist_metro": dm, "dist_it_park": di,
            }
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400

if __name__ == "__main__":
    app.run(debug=True, port=5001)
