"""
05_converters/parser_utils.py
==============================
Shared raw-string extraction utilities used by all converter scripts.

Philosophy
----------
These functions extract values from raw messy strings.
They do NOT clean, normalize, or standardize anything.
If a value is ambiguous or partially present, keep it as-is.
Nulls stay null. Garbage stays garbage.
The preprocessing step handles everything else.

Every function returns the raw extracted string (or None),
NOT a typed Python int/float/bool.
"""

import re
import json


# ─────────────────────────────────────────────────────────────────────────────
# JSON-LD parsing
# ─────────────────────────────────────────────────────────────────────────────

def parse_all_jsonld(raw_jsonld: str) -> list:
    if not raw_jsonld or str(raw_jsonld).strip() in ("", "nan", "None"):
        return []
    blobs = str(raw_jsonld).split("|||NEXT|||")
    results = []
    for blob in blobs:
        blob = blob.strip()
        if not blob:
            continue
        try:
            results.append(json.loads(blob))
        except Exception:
            try:
                results.append(json.loads(blob.replace('""', '"')))
            except Exception:
                results.append({"_raw_unparseable": blob[:500]})
    return results


def find_listing_jsonld(jsonld_list: list) -> dict:
    listing_types = {
        "apartment", "house", "residence", "realestate",
        "realestatelisting", "product", "place"
    }
    for obj in jsonld_list:
        t = str(obj.get("@type", "") or obj.get("type", "")).lower()
        if any(lt in t for lt in listing_types):
            return obj
    if jsonld_list:
        return max(jsonld_list, key=lambda o: len(str(o)))
    return {}


def extract_from_jsonld(raw_jsonld: str) -> dict:
    out = {}
    blobs = parse_all_jsonld(raw_jsonld)
    if not blobs:
        return out
    obj = find_listing_jsonld(blobs)
    if not obj:
        return out

    out["jld_name"]          = str(obj.get("name", "") or "").strip() or None
    out["jld_description"]   = str(obj.get("description", "") or "").strip() or None
    out["jld_url"]           = str(obj.get("url", "") or "").strip() or None
    out["jld_numberOfRooms"] = str(obj.get("numberOfRooms", "") or "").strip() or None
    out["jld_bathrooms"]     = str(
        obj.get("numberOfBathroomsTotal", "")
        or obj.get("numberOfBathrooms", "") or ""
    ).strip() or None

    fs = obj.get("floorSize", {})
    if isinstance(fs, dict):
        out["jld_floorSize"] = str(fs.get("value", "") or fs.get("name", "") or "").strip() or None
        out["jld_floorUnit"] = str(fs.get("unitCode", "") or fs.get("unitText", "") or "").strip() or None
    elif fs:
        out["jld_floorSize"] = str(fs).strip()

    out["jld_price"] = str(obj.get("price", "") or obj.get("offers", {}) or "").strip() or None

    addr = obj.get("address", {})
    if isinstance(addr, dict):
        out["jld_locality"]   = str(addr.get("addressLocality", "") or "").strip() or None
        out["jld_region"]     = str(addr.get("addressRegion", "") or "").strip() or None
        out["jld_street"]     = str(addr.get("streetAddress", "") or "").strip() or None
        out["jld_postalCode"] = str(addr.get("postalCode", "") or "").strip() or None
    elif addr:
        out["jld_address_raw"] = str(addr)[:300]

    geo = obj.get("geo", {})
    if isinstance(geo, dict):
        out["jld_latitude"]  = str(geo.get("latitude", "") or "").strip() or None
        out["jld_longitude"] = str(geo.get("longitude", "") or "").strip() or None

    out["jld_propertyType"] = str(obj.get("@type", "") or obj.get("type", "") or "").strip() or None

    amenities = obj.get("amenityFeature", [])
    if amenities:
        if isinstance(amenities, list):
            out["jld_amenities"] = " | ".join(
                str(a.get("name", a) if isinstance(a, dict) else a) for a in amenities
            )
        else:
            out["jld_amenities"] = str(amenities)[:500]

    return out


# ─────────────────────────────────────────────────────────────────────────────
# Overview items parser
# ─────────────────────────────────────────────────────────────────────────────

def parse_overview_items(raw_overview: str) -> dict:
    out = {}
    if not raw_overview or str(raw_overview).strip() in ("", "nan", "None"):
        return out

    for item in str(raw_overview).split("|||"):
        item = item.strip()
        if not item:
            continue
        if "::" in item:
            parts = item.split("::", 1)
        elif ":" in item:
            parts = item.split(":", 1)
        else:
            continue
        if len(parts) < 2:
            continue

        label = parts[0].strip().lower()
        value = parts[1].strip()
        if not value or value.lower() in ("n/a", "-", "na"):
            value = None

        if any(k in label for k in ["carpet", "super built", "built up", "builtup", "area", "sqft", "sq ft", "size"]):
            if "carpet" in label:
                out["ov_carpet_area"] = value
            else:
                out["ov_total_area"]  = value
        elif any(k in label for k in ["bedroom", "bhk", "room"]):
            out["ov_bhk"]            = value
        elif any(k in label for k in ["bathroom", "bath"]):
            out["ov_bathrooms"]      = value
        elif "balcon" in label:
            out["ov_balconies"]      = value
        elif "total floor" in label:
            out["ov_total_floors"]   = value
        elif "floor" in label:
            out["ov_floor_no"]       = value
        elif "furnish" in label:
            out["ov_furnishing"]     = value
        elif "facing" in label:
            out["ov_facing"]         = value
        elif "age" in label or ("year" in label and "built" in label):
            out["ov_property_age"]   = value
        elif "availab" in label or "possession" in label:
            out["ov_availability"]   = value
        elif "ownership" in label or "owner type" in label:
            out["ov_ownership_type"] = value
        elif "listed by" in label or "owner" in label or "agent" in label or "broker" in label:
            out["ov_listed_by"]      = value
        elif "parking" in label:
            out["ov_parking"]        = value
        elif "rera" in label:
            out["ov_rera"]           = value
        elif "mainten" in label:
            out["ov_maintenance"]    = value
        elif "society" in label or "project" in label or "building" in label:
            out["ov_society_name"]   = value
        elif "property type" in label or "prop type" in label:
            out["ov_property_type"]  = value
        elif "transaction" in label or "listing type" in label:
            out["ov_transaction_type"] = value
        elif "price" in label or "cost" in label:
            out["ov_price"]          = value
        elif "rent" in label:
            out["ov_rent"]           = value
        elif "deposit" in label or "security" in label:
            out["ov_deposit"]        = value
        elif "lift" in label or "elevator" in label:
            out["ov_lift"]           = value
        elif "power" in label or "backup" in label:
            out["ov_power_backup"]   = value
        elif "water" in label:
            out["ov_water_supply"]   = value
        elif "plot" in label:
            out["ov_plot_area"]      = value
        else:
            safe_label = re.sub(r"[^a-z0-9]", "_", label)[:30]
            out[f"ov_misc_{safe_label}"] = value

    return out


# ─────────────────────────────────────────────────────────────────────────────
# Price extractor
# ─────────────────────────────────────────────────────────────────────────────

def extract_price(raw_price: str) -> dict:
    out = {"raw_price_extracted": None, "raw_price_type_hint": None}
    if not raw_price or str(raw_price).strip() in ("", "nan", "None"):
        return out
    p = str(raw_price).strip()
    out["raw_price_extracted"] = p
    p_lower = p.lower()
    if any(k in p_lower for k in ["/month", "per month", "/mo", "/m"]):
        out["raw_price_type_hint"] = "rent"
    elif any(k in p_lower for k in ["cr", "lakh", " l ", "sale", "buy"]):
        out["raw_price_type_hint"] = "sale"
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Title extractor
# ─────────────────────────────────────────────────────────────────────────────

def extract_from_title(raw_h1: str) -> dict:
    out = {}
    if not raw_h1 or str(raw_h1).strip() in ("", "nan", "None"):
        return out
    h = str(raw_h1).strip()

    m = re.search(r"(\d+\s*(?:BHK|RK|Bedroom|bedroom|bhk)(?:\s*\+\s*\w+)?)", h, re.IGNORECASE)
    if m:
        out["title_bhk"] = m.group(1).strip()

    for pt in ["Multistorey Apartment", "Builder Floor", "Studio Apartment",
               "Penthouse", "Villa", "Independent House", "Residential Plot",
               "Apartment", "Flat", "House"]:
        if pt.lower() in h.lower():
            out["title_property_type"] = pt
            break

    if re.search(r"\bfor\s+sale\b", h, re.IGNORECASE):
        out["title_transaction"] = "sale"
    elif re.search(r"\bfor\s+rent\b|\bfor\s+lease\b", h, re.IGNORECASE):
        out["title_transaction"] = "rent"

    m = re.search(r"\bin\s+([^,\n|]+?)(?:,\s*Bangalore|,\s*Bengaluru|$)", h, re.IGNORECASE)
    if m:
        out["title_locality"] = m.group(1).strip()

    m = re.search(r"(\d[\d,]*(?:\.\d+)?)\s*(?:sq\.?ft|sqft|sq\s*ft|Sq\.?Ft)", h, re.IGNORECASE)
    if m:
        out["title_area"] = m.group(0).strip()

    return out


# ─────────────────────────────────────────────────────────────────────────────
# Location extractor
# ─────────────────────────────────────────────────────────────────────────────

def extract_location(raw_address: str, raw_breadcrumb: str) -> dict:
    out = {}
    if raw_address and str(raw_address).strip() not in ("", "nan", "None"):
        out["addr_raw_full"] = str(raw_address).strip()
        parts = [p.strip() for p in str(raw_address).split(",") if p.strip()]
        if parts:
            out["addr_locality"] = parts[0]
        if len(parts) > 1:
            out["addr_subarea"]  = parts[1]
        if len(parts) > 2:
            out["addr_city"]     = parts[2]

    if raw_breadcrumb and str(raw_breadcrumb).strip() not in ("", "nan", "None"):
        out["breadcrumb_raw"] = str(raw_breadcrumb).strip()
        crumbs = [c.strip() for c in str(raw_breadcrumb).split(">") if c.strip()]
        for crumb in reversed(crumbs):
            if crumb.lower() not in ("home", "buy", "sale", "rent", "bangalore",
                                      "bengaluru", "residential", "property", ""):
                out["breadcrumb_locality"] = crumb
                break
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Amenities extractor
# ─────────────────────────────────────────────────────────────────────────────

def extract_amenities(raw_amenities: str) -> dict:
    out = {"amenities_raw_blob": None}
    if not raw_amenities or str(raw_amenities).strip() in ("", "nan", "None"):
        return out
    blob = str(raw_amenities).strip()
    out["amenities_raw_blob"] = blob
    blob_lower = blob.lower()

    checks = {
        "amenity_gym":              ["gym", "gymnasium", "fitness"],
        "amenity_pool":             ["swimming", "pool"],
        "amenity_clubhouse":        ["clubhouse", "club house", "community hall"],
        "amenity_lift":             ["lift", "elevator"],
        "amenity_power_backup":     ["power backup", "generator", "dg backup"],
        "amenity_security":         ["security", "guard", "cctv", "surveillance"],
        "amenity_park":             [" park", "garden", "green", "lawn"],
        "amenity_children_play":    ["children", "kids", "play area", "play ground"],
        "amenity_visitor_parking":  ["visitor parking", "guest parking"],
        "amenity_water_supply":     ["water supply", "24/7 water", "24x7 water", "overhead tank"],
        "amenity_intercom":         ["intercom", "video door"],
        "amenity_gas_pipeline":     ["gas pipeline", "piped gas", "png"],
        "amenity_rainwater":        ["rainwater", "rain water"],
        "amenity_covered_parking":  ["covered parking", "stilt parking", "basement parking"],
        "amenity_sports":           ["tennis", "badminton", "cricket", "basketball"],
        "amenity_jogging":          ["jogging", "walking track", "cycling"],
        "amenity_indoor_games":     ["indoor games", "table tennis", "billiards"],
        "amenity_vastu":            ["vastu", "vaastu"],
    }
    for field, keywords in checks.items():
        out[field] = "Yes" if any(kw in blob_lower for kw in keywords) else None
    return out


# ─────────────────────────────────────────────────────────────────────────────
# OG meta extractor
# ─────────────────────────────────────────────────────────────────────────────

def extract_og_meta(row_dict: dict) -> dict:
    out = {}
    for key, val in row_dict.items():
        if not key.startswith("raw_meta_"):
            continue
        if not val or str(val).strip() in ("", "nan", "None"):
            continue
        k = key.lower()
        if "title" in k:
            out["og_title"]       = str(val).strip()
        elif "description" in k:
            out["og_description"] = str(val)[:300].strip()
        elif "price" in k:
            out["og_price"]       = str(val).strip()
        elif "url" in k:
            out["og_url"]         = str(val).strip()
        elif "image" in k:
            out["og_image"]       = str(val).strip()
        elif "site_name" in k:
            out["og_site_name"]   = str(val).strip()
    return out


# ─────────────────────────────────────────────────────────────────────────────
# data-* attribute extractor
# ─────────────────────────────────────────────────────────────────────────────

def extract_data_attrs(row_dict: dict) -> dict:
    out = {}
    for key, val in row_dict.items():
        if not key.startswith("raw_attr_"):
            continue
        if not val or str(val).strip() in ("", "nan", "None"):
            continue
        attr_name = key.replace("raw_attr_data-", "").replace("raw_attr_", "")
        out[f"attr_{attr_name}"] = str(val).strip()
    return out


# ─────────────────────────────────────────────────────────────────────────────
# API JSON parser
# ─────────────────────────────────────────────────────────────────────────────

def parse_api_json(raw_api_json: str) -> dict:
    out = {}
    if not raw_api_json or str(raw_api_json).strip() in ("", "nan", "None"):
        return out
    try:
        item = json.loads(str(raw_api_json))
    except Exception:
        try:
            item = json.loads(str(raw_api_json).replace('""', '"'))
        except Exception:
            out["api_parse_error"] = str(raw_api_json)[:200]
            return out

    field_map = {
        "id":                   "api_id",
        "slug":                 "api_slug",
        "bhkType":              "api_bhk",
        "bedrooms":             "api_bhk",
        "bathrooms":            "api_bathrooms",
        "balconies":            "api_balconies",
        "carpetArea":           "api_carpet_area",
        "buildUpArea":          "api_buildup_area",
        "superBuiltupArea":     "api_super_buildup_area",
        "price":                "api_price",
        "expectedPrice":        "api_asking_price",
        "rent":                 "api_rent",
        "locality":             "api_locality",
        "localityName":         "api_locality",
        "society":              "api_society",
        "projectName":          "api_society",
        "pincode":              "api_pincode",
        "latitude":             "api_latitude",
        "longitude":            "api_longitude",
        "floorNo":              "api_floor_no",
        "floorNumber":          "api_floor_no",
        "totalFloors":          "api_total_floors",
        "facing":               "api_facing",
        "furnishingStatus":     "api_furnishing",
        "propertyType":         "api_property_type",
        "availableFrom":        "api_availability",
        "possessionDate":       "api_possession_date",
        "possessionStatus":     "api_availability",
        "reraRegistered":       "api_rera",
        "maintenanceCharge":    "api_maintenance",
        "carParking":           "api_parking",
        "coveredParking":       "api_covered_parking",
        "ownershipType":        "api_ownership_type",
        "propertyId":           "api_id",
        "priceMin":             "api_asking_price",
        "rentMin":              "api_rent",
        "url":                  "api_url",
        "priceAppreciationPct": "api_price_appreciation",
        "avgRentInLocality":    "api_avg_locality_rent",
        "isNew":                "api_is_new_project",
    }
    for src_key, dest_key in field_map.items():
        if src_key in item and item[src_key] is not None:
            if dest_key not in out:
                out[dest_key] = str(item[src_key]).strip()

    amenities = item.get("amenities", [])
    if amenities and isinstance(amenities, list):
        out["api_amenities"] = " | ".join(str(a) for a in amenities)

    return out


# ─────────────────────────────────────────────────────────────────────────────
# TARGET COLUMNS
# ─────────────────────────────────────────────────────────────────────────────

TARGET_COLUMNS = [
    # Identifiers
    "source", "listing_url", "listing_type", "scraped_at", "fetch_error",
    "is_synthetic", "synthetic_scenario",

    # Structural
    "location", "area_raw", "carpet_area_raw", "bhk_raw", "bathrooms_raw",
    "balconies_raw", "property_type_raw", "floor_no_raw", "total_floors_raw",
    "furnishing_raw", "property_age_raw", "ownership_type_raw",
    "society_name_raw", "availability_raw", "possession_date_raw",
    "facing_raw", "parking_raw", "lift_raw", "power_backup_raw",
    "listed_by_raw", "rera_raw", "maintenance_raw",

    # Financial
    "asking_price_raw", "monthly_rent_raw", "price_per_sqft_raw",
    "deposit_raw",

    # Location
    "latitude_raw", "longitude_raw", "locality_raw", "subarea_raw",
    "city_raw", "pincode_raw",

    # Amenities
    "amenities_raw_blob",
    "amenity_gym", "amenity_pool", "amenity_clubhouse", "amenity_lift",
    "amenity_power_backup", "amenity_security", "amenity_park",
    "amenity_children_play", "amenity_visitor_parking", "amenity_water_supply",
    "amenity_intercom", "amenity_gas_pipeline", "amenity_rainwater",
    "amenity_covered_parking", "amenity_sports", "amenity_jogging",
    "amenity_indoor_games", "amenity_vastu",

    # Supplementary blobs
    "raw_description", "raw_tables_dump", "raw_jsonld",
    "og_title", "og_description", "og_price",

    # Source-specific extras
    "api_avg_locality_rent", "api_price_appreciation", "api_is_new_project",
    "society_rating_raw",
]


# ─────────────────────────────────────────────────────────────────────────────
# Master row converter
# ─────────────────────────────────────────────────────────────────────────────

def convert_row(raw_row: dict) -> dict:
    out = {col: None for col in TARGET_COLUMNS}

    out["source"]             = raw_row.get("source")
    out["listing_url"]        = raw_row.get("listing_url")
    out["listing_type"]       = raw_row.get("listing_type")
    out["scraped_at"]         = raw_row.get("scraped_at")
    out["fetch_error"]        = raw_row.get("fetch_error")
    out["is_synthetic"]       = raw_row.get("is_synthetic")
    out["synthetic_scenario"] = raw_row.get("synthetic_scenario")

    jld        = extract_from_jsonld(raw_row.get("raw_jsonld", ""))
    ov         = parse_overview_items(
                     raw_row.get("raw_overview_items", "")
                     or raw_row.get("raw_detail_items", "")
                     or raw_row.get("raw_details_blob", ""))
    title_data = extract_from_title(raw_row.get("raw_h1", "") or raw_row.get("raw_page_title", ""))
    loc_data   = extract_location(raw_row.get("raw_address_block", ""), raw_row.get("raw_breadcrumb", ""))
    amenity_data = extract_amenities(raw_row.get("raw_amenities_blob", ""))
    og_data    = extract_og_meta(raw_row)
    attr_data  = extract_data_attrs(raw_row)
    api_data   = parse_api_json(raw_row.get("raw_api_item_json", ""))

    out["locality_raw"]      = (api_data.get("api_locality") or jld.get("jld_locality")
                                 or loc_data.get("addr_locality") or loc_data.get("breadcrumb_locality")
                                 or title_data.get("title_locality"))
    out["location"]          = out["locality_raw"]
    out["subarea_raw"]       = loc_data.get("addr_subarea")
    out["city_raw"]          = loc_data.get("addr_city") or jld.get("jld_region")
    out["pincode_raw"]       = api_data.get("api_pincode") or jld.get("jld_postalCode")
    out["latitude_raw"]      = (api_data.get("api_latitude") or jld.get("jld_latitude")
                                 or attr_data.get("attr_lat") or attr_data.get("attr_data-lat"))
    out["longitude_raw"]     = (api_data.get("api_longitude") or jld.get("jld_longitude")
                                 or attr_data.get("attr_lng") or attr_data.get("attr_data-lng"))

    out["bhk_raw"]           = (api_data.get("api_bhk") or jld.get("jld_numberOfRooms")
                                 or ov.get("ov_bhk") or title_data.get("title_bhk"))
    out["area_raw"]          = (api_data.get("api_buildup_area") or api_data.get("api_super_buildup_area")
                                 or jld.get("jld_floorSize") or ov.get("ov_total_area")
                                 or title_data.get("title_area"))
    out["carpet_area_raw"]   = api_data.get("api_carpet_area") or ov.get("ov_carpet_area")
    out["bathrooms_raw"]     = (api_data.get("api_bathrooms") or jld.get("jld_bathrooms")
                                 or ov.get("ov_bathrooms"))
    out["balconies_raw"]     = api_data.get("api_balconies") or ov.get("ov_balconies")
    out["property_type_raw"] = (api_data.get("api_property_type") or ov.get("ov_property_type")
                                  or title_data.get("title_property_type") or jld.get("jld_propertyType"))
    out["floor_no_raw"]      = api_data.get("api_floor_no") or ov.get("ov_floor_no")
    out["total_floors_raw"]  = api_data.get("api_total_floors") or ov.get("ov_total_floors")
    out["furnishing_raw"]    = api_data.get("api_furnishing") or ov.get("ov_furnishing")
    out["property_age_raw"]  = ov.get("ov_property_age")
    out["availability_raw"]  = api_data.get("api_availability") or ov.get("ov_availability")
    out["possession_date_raw"] = api_data.get("api_possession_date")
    out["ownership_type_raw"]  = api_data.get("api_ownership_type") or ov.get("ov_ownership_type")
    out["society_name_raw"]  = (api_data.get("api_society") or ov.get("ov_society_name")
                                  or og_data.get("og_site_name"))
    out["facing_raw"]        = api_data.get("api_facing") or ov.get("ov_facing")
    out["parking_raw"]       = api_data.get("api_parking") or ov.get("ov_parking")
    out["lift_raw"]          = ov.get("ov_lift")
    out["power_backup_raw"]  = ov.get("ov_power_backup")
    out["listed_by_raw"]     = ov.get("ov_listed_by")
    out["rera_raw"]          = api_data.get("api_rera") or ov.get("ov_rera")

    price_data    = extract_price(raw_row.get("raw_price", ""))
    raw_price_str = price_data.get("raw_price_extracted")
    price_hint    = price_data.get("raw_price_type_hint")
    effective_type = (raw_row.get("listing_type") or price_hint or "sale").lower()

    if "rent" in effective_type:
        out["monthly_rent_raw"] = ov.get("ov_rent") or api_data.get("api_rent") or raw_price_str
        out["asking_price_raw"] = ov.get("ov_price") or api_data.get("api_asking_price") or raw_row.get("raw_price_secondary")
    else:
        out["asking_price_raw"] = (ov.get("ov_price") or api_data.get("api_asking_price")
                                    or api_data.get("api_price") or raw_price_str)
        out["monthly_rent_raw"] = ov.get("ov_rent") or api_data.get("api_rent")

    out["maintenance_raw"]   = (api_data.get("api_maintenance") or ov.get("ov_maintenance")
                                  or raw_row.get("raw_maintenance"))
    out["deposit_raw"]       = ov.get("ov_deposit")

    out.update(amenity_data)

    out["og_title"]       = og_data.get("og_title")
    out["og_description"] = og_data.get("og_description")
    out["og_price"]       = og_data.get("og_price")

    out["api_avg_locality_rent"]  = api_data.get("api_avg_locality_rent")
    out["api_price_appreciation"] = api_data.get("api_price_appreciation")
    out["api_is_new_project"]     = api_data.get("api_is_new_project")
    out["society_rating_raw"]     = raw_row.get("raw_society_rating_block")

    out["raw_description"] = raw_row.get("raw_description")
    out["raw_tables_dump"] = raw_row.get("raw_tables_dump")
    out["raw_jsonld"]      = raw_row.get("raw_jsonld")

    return out