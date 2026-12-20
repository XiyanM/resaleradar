from pathlib import Path
from datetime import date
import os
import tempfile
import boto3
import numpy as np
import pandas as pd
import xgboost as xgb
import shap
from sklearn.isotonic import IsotonicRegression

from backend.blocks import BLOCK_KEY, REQUIRED_COLUMNS, build_block_profiles
from backend.schemas import TOWNS, FLAT_MODELS

# ── Paths ────────────────────────────────────────────────────────────────────

BASE_DIR   = Path(__file__).parent.parent
DATA_DIR   = BASE_DIR / "data" / "processed"

# ── Load models from S3 (once at startup) ────────────────────────────────────

S3_BUCKET = os.environ.get("S3_BUCKET", "resaleradar")
MODEL_PREFIX = os.environ.get("MODEL_PREFIX", "models/")

_s3 = boto3.client("s3")


def _load_model(filename: str) -> xgb.Booster:
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
        _s3.download_fileobj(S3_BUCKET, f"{MODEL_PREFIX}{filename}", tmp)
        tmp_path = tmp.name
    m = xgb.Booster()
    m.load_model(tmp_path)
    os.remove(tmp_path)
    return m


model_baseline = _load_model("xgb_geo_baseline.json")
model_q10      = _load_model("xgb_geo_q10.json")
model_q50      = _load_model("xgb_geo_q50.json")
model_q90      = _load_model("xgb_geo_q90.json")

explainer = shap.TreeExplainer(model_baseline)

# ── Load amenity data (once at startup) ──────────────────────────────────────

_mrt      = pd.read_csv(DATA_DIR / "mrt_stations_geocoded.csv", parse_dates=["opening_date"])
_schools  = pd.read_csv(DATA_DIR / "schools_geocoded.csv")
_hawkers  = pd.read_csv(DATA_DIR / "hawker_centres.csv")
_malls    = pd.read_csv(DATA_DIR / "malls_geocoded.csv")
_buses    = pd.read_csv(DATA_DIR / "bus_stops.csv")
_expy     = pd.read_csv(DATA_DIR / "expressway_coords.csv")

# ── Block lookups: town inference and block profiles ─────────────────────────
# One read of the transactions snapshot feeds both. The frame is dropped
# afterwards; only the per-block summaries stay in memory.
_transactions = pd.read_csv(BASE_DIR / "data" / "raw" / "hdb_resale_transactions.csv",
                            usecols=REQUIRED_COLUMNS + ["town"])
_block_town = pd.read_csv(DATA_DIR / "geocoded_addresses.csv").merge(
    _transactions[BLOCK_KEY + ["town"]].drop_duplicates(subset=BLOCK_KEY),
    on=BLOCK_KEY,
    how="left"
)
_block_profiles = build_block_profiles(_transactions)
del _transactions

_block_town_lats = _block_town["latitude"].values
_block_town_lons = _block_town["longitude"].values
_block_town_towns = _block_town["town"].values
_block_town_numbers = _block_town["block"].astype(str).str.upper().values

# Max distance between the geocoded point and a same-numbered block. Both come
# from OneMap's search, so a real match is ~0 m; this only absorbs small drift.
BLOCK_MATCH_MAX_M = 150.0

# ── Mature estates ────────────────────────────────────────────────────────────

MATURE_ESTATES = {
    "ANG MO KIO", "BEDOK", "BISHAN", "BUKIT MERAH", "BUKIT TIMAH",
    "CENTRAL AREA", "CLEMENTI", "GEYLANG", "KALLANG/WHAMPOA",
    "MARINE PARADE", "PASIR RIS", "QUEENSTOWN", "SERANGOON",
    "TAMPINES", "TOA PAYOH",
}

# ── Flat type encoding (label encoding from nb02) ─────────────────────────────

FLAT_TYPE_MAP = {
    "1 ROOM":           1,
    "2 ROOM":           2,
    "3 ROOM":           3,
    "4 ROOM":           4,
    "5 ROOM":           5,
    "EXECUTIVE":        6,
    "MULTI-GENERATION": 7,
}

# ── CBD coordinates (Raffles Place) ──────────────────────────────────────────

CBD_LAT = 1.2830
CBD_LON = 103.8511

# ── Feature names (must match nb07 training order exactly) ───────────────────

FEATURE_NAMES = (
    [
        "floor_area_sqm", "year", "transaction_month",
        "storey_midpoint", "remaining_lease_years", "flat_type_encoded",
        "dist_nearest_mrt", "num_mrt_within_1km", "num_mrt_within_2km",
        "dist_nearest_school", "num_schools_within_1km",
        "dist_nearest_primary_school", "num_primary_schools_within_1km",
        "dist_nearest_mall", "num_malls_within_2km",
        "dist_nearest_hawker", "num_hawkers_within_500m",
        "dist_to_cbd", "dist_nearest_expressway", "dist_nearest_bus_stop",
        "num_bus_stops_within_300m", "is_mature_estate",
    ]
    + [f"town_{t}"       for t in TOWNS]
    + [f"flat_model_{m}" for m in FLAT_MODELS]
)

# ── Haversine ─────────────────────────────────────────────────────────────────

def _haversine(lat1: float, lon1: float, lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    """
    Returns distances in km from a single point (lat1, lon1)
    to an array of points (lats, lons).
    All inputs in decimal degrees.
    """
    R = 6371.0
    dlat = np.radians(lats - lat1)
    dlon = np.radians(lons - lon1)
    a = np.sin(dlat / 2) ** 2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lats)) * np.sin(dlon / 2) ** 2
    return R * 2 * np.arcsin(np.sqrt(a))

def _infer_town(lat: float, lon: float) -> str:
    """Return the HDB town of the nearest geocoded block to the given coordinates."""
    dists = _haversine(lat, lon, _block_town_lats, _block_town_lons)
    return str(_block_town_towns[dists.argmin()])


def find_block_profile(lat: float, lon: float, blk: str) -> dict | None:
    """
    Return the resale-history profile of block `blk` at (lat, lon), or None.

    Only blocks numbered `blk` (case-insensitive) are considered; of those the
    nearest wins, if it is within BLOCK_MATCH_MAX_M. Matching on the number
    keeps neighbouring blocks apart (138A vs 138B), and taking the nearest
    keeps same-numbered blocks on nearby streets apart (17 Tiong Bahru Rd vs
    17 Seng Poh Rd, 38 m).
    """
    idx = np.flatnonzero(_block_town_numbers == blk.strip().upper())
    if len(idx) == 0:
        return None
    dists_m = _haversine(lat, lon, _block_town_lats[idx], _block_town_lons[idx]) * 1000
    nearest = int(dists_m.argmin())
    if dists_m[nearest] > BLOCK_MATCH_MAX_M:
        return None
    row = _block_town.iloc[idx[nearest]]
    profile = _block_profiles.get((row["block"], row["street_name"]))
    if profile is None:
        return None
    return {
        "block": str(row["block"]),
        "street_name": str(row["street_name"]),
        "distance_m": round(float(dists_m[nearest]), 1),
        **profile,
    }

# ── Geo feature computation ───────────────────────────────────────────────────

def _compute_geo_features(lat: float, lon: float, transaction_year: int, transaction_month: int) -> tuple[dict, dict]:
    tx_date = date(transaction_year, transaction_month, 1)

    # MRT -- filter to stations open at time of transaction
    mrt_open = _mrt[_mrt["opening_date"].dt.date <= tx_date]
    mrt_dist = _haversine(lat, lon, mrt_open["latitude"].values, mrt_open["longitude"].values)
    dist_nearest_mrt    = float(mrt_dist.min()) if len(mrt_dist) else 99.0
    num_mrt_within_1km  = int((mrt_dist <= 1.0).sum())
    num_mrt_within_2km  = int((mrt_dist <= 2.0).sum())
    nearest_mrt_idx     = int(mrt_dist.argmin()) if len(mrt_dist) else None
    nearest_mrt_row     = mrt_open.iloc[nearest_mrt_idx] if nearest_mrt_idx is not None else None

    # Schools (all schools, no temporal filter)
    school_dist = _haversine(lat, lon, _schools["latitude"].values, _schools["longitude"].values)
    dist_nearest_school      = float(school_dist.min())
    num_schools_within_1km   = int((school_dist <= 1.0).sum())
    nearest_school_idx = int(school_dist.argmin())
    nearest_school_row = _schools.iloc[nearest_school_idx]

    # Primary schools only
    primary  = _schools[_schools["mainlevel_code"] == "PRIMARY"]
    pri_dist = _haversine(lat, lon, primary["latitude"].values, primary["longitude"].values)
    dist_nearest_primary_school    = float(pri_dist.min()) if len(pri_dist) else 99.0
    num_primary_schools_within_1km = int((pri_dist <= 1.0).sum())


    # Hawker centres -- filter to centres open at time of transaction
    hawker_open = _hawkers[
        (_hawkers["status"].str.startswith("Existing")) |
        (_hawkers["completion_year"] <= transaction_year)
    ]
    hawker_dist = _haversine(lat, lon, hawker_open["latitude"].values, hawker_open["longitude"].values)
    dist_nearest_hawker     = float(hawker_dist.min()) if len(hawker_dist) else 99.0
    num_hawkers_within_500m = int((hawker_dist <= 0.5).sum())
    nearest_hawker_idx  = int(hawker_dist.argmin()) if len(hawker_dist) else None
    nearest_hawker_row  = hawker_open.iloc[nearest_hawker_idx] if nearest_hawker_idx is not None else None

    # Malls
    mall_dist = _haversine(lat, lon, _malls["latitude"].values, _malls["longitude"].values)
    dist_nearest_mall    = float(mall_dist.min())
    num_malls_within_2km = int((mall_dist <= 2.0).sum())
    nearest_mall_idx    = int(mall_dist.argmin())
    nearest_mall_row    = _malls.iloc[nearest_mall_idx]

    # Bus stops
    bus_dist = _haversine(lat, lon, _buses["latitude"].values, _buses["longitude"].values)
    dist_nearest_bus_stop     = float(bus_dist.min())
    num_bus_stops_within_300m = int((bus_dist <= 0.3).sum())

    # Expressways
    expy_dist = _haversine(lat, lon, _expy["latitude"].values, _expy["longitude"].values)
    dist_nearest_expressway = float(expy_dist.min())

    # CBD
    dist_to_cbd = float(_haversine(lat, lon, np.array([CBD_LAT]), np.array([CBD_LON]))[0])

    geo_features = {
        "dist_nearest_mrt":               dist_nearest_mrt,
        "num_mrt_within_1km":             num_mrt_within_1km,
        "num_mrt_within_2km":             num_mrt_within_2km,
        "dist_nearest_school":            dist_nearest_school,
        "num_schools_within_1km":         num_schools_within_1km,
        "dist_nearest_primary_school":    dist_nearest_primary_school,
        "num_primary_schools_within_1km": num_primary_schools_within_1km,
        "dist_nearest_mall":              dist_nearest_mall,
        "num_malls_within_2km":           num_malls_within_2km,
        "dist_nearest_hawker":            dist_nearest_hawker,
        "num_hawkers_within_500m":        num_hawkers_within_500m,
        "dist_nearest_bus_stop":          dist_nearest_bus_stop,
        "num_bus_stops_within_300m":      num_bus_stops_within_300m,
        "dist_nearest_expressway":        dist_nearest_expressway,
        "dist_to_cbd":                    dist_to_cbd,
    }

    nearest_amenities = {
        "mrt": {
            "name": str(nearest_mrt_row["station_name"]) if nearest_mrt_row is not None else None,
            "lat":  float(nearest_mrt_row["latitude"])   if nearest_mrt_row is not None else None,
            "lon":  float(nearest_mrt_row["longitude"])  if nearest_mrt_row is not None else None,
        },
        "school": {
            "name": str(nearest_school_row["school_name"]) if nearest_school_row is not None else None,
            "lat":  float(nearest_school_row["latitude"])  if nearest_school_row is not None else None,
            "lon":  float(nearest_school_row["longitude"]) if nearest_school_row is not None else None,
        },
        "hawker": {
            "name": str(nearest_hawker_row["name"]) if nearest_hawker_row is not None else None,
            "lat":  float(nearest_hawker_row["latitude"]) if nearest_hawker_row is not None else None,
            "lon":  float(nearest_hawker_row["longitude"]) if nearest_hawker_row is not None else None,
        },
        "mall": {
            "name": str(nearest_mall_row["mall_name"]),
            "lat":  float(nearest_mall_row["latitude"]),
            "lon":  float(nearest_mall_row["longitude"]),
        },
    }

    return geo_features, nearest_amenities

# ── Categorical expansion ─────────────────────────────────────────────────────

def _expand_categoricals(features: dict) -> dict:
    for town in TOWNS:
        features[f"town_{town}"] = 1 if features["town"] == town else 0
    for model_name in FLAT_MODELS:
        features[f"flat_model_{model_name}"] = 1 if features["flat_model"] == model_name else 0
    del features["town"]
    del features["flat_model"]
    return features
# ── Monotonic-lease-corrected quantile prediction ─────────────────────────────

_LEASE_FEATURE_IDX = FEATURE_NAMES.index("remaining_lease_years")
_LEASE_GRID = np.arange(1, 100, dtype=np.float32)  # full valid lease range, 1..99 years

def _monotonic_lease_predict(model: xgb.Booster, features: dict) -> float:

    base_row = np.array([features[f] for f in FEATURE_NAMES], dtype=np.float32)
    rows = np.tile(base_row, (len(_LEASE_GRID), 1))
    rows[:, _LEASE_FEATURE_IDX] = _LEASE_GRID

    dmat = xgb.DMatrix(rows, feature_names=FEATURE_NAMES)
    raw_preds = model.predict(dmat)

    iso = IsotonicRegression(increasing=True, out_of_bounds="clip")
    corrected = iso.fit_transform(_LEASE_GRID, raw_preds)

    requested_lease = features["remaining_lease_years"]
    return float(np.interp(requested_lease, _LEASE_GRID, corrected))

# ── Main predict function ─────────────────────────────────────────────────────

def predict(req: dict) -> dict:
    # Geo features + nearest amenity coordinates
    geo, nearest_amenities = _compute_geo_features(
        req["lat"], req["lon"], req["transaction_year"], req["transaction_month"]
    )

    # Apply what-if overrides if present
    overrides = req.get("feature_overrides") or {}
    geo.update(overrides)

    # Derived scalar features
    remaining_lease_years = req.get("remaining_lease_years") or (99 - (req["transaction_year"] - req["lease_commence_date"]))
    flat_type_encoded     = FLAT_TYPE_MAP[req["flat_type"]]
    town = _infer_town(req["lat"], req["lon"])
    is_mature_estate = 1 if town in MATURE_ESTATES else 0
    # Assemble feature dict
    features = {
        "floor_area_sqm":        req["floor_area_sqm"],
        "year":                  req["transaction_year"],
        "transaction_month":     req["transaction_month"],
        "storey_midpoint":       req["storey_midpoint"],
        "remaining_lease_years": remaining_lease_years,
        "flat_type_encoded":     flat_type_encoded,
        "is_mature_estate":      is_mature_estate,
        "town":                  town,
        "flat_model":            req["flat_model"],
        **geo,
    }

    # Snapshot feature values before expanding categoricals (for frontend slider init)
    feature_values = {
        "dist_nearest_mrt": geo["dist_nearest_mrt"],
        "dist_to_cbd":      geo["dist_to_cbd"],
    }

    features = _expand_categoricals(features)

    # Build numpy array in exact training order
    values  = np.array([[features[f] for f in FEATURE_NAMES]], dtype=np.float32)
    dmatrix = xgb.DMatrix(values, feature_names=FEATURE_NAMES)

    # Quantile predictions — isotonic-corrected to guarantee monotonicity in lease
    q10 = _monotonic_lease_predict(model_q10, features)
    q50 = _monotonic_lease_predict(model_q50, features)
    q90 = _monotonic_lease_predict(model_q90, features)

    crossing = not (q10 <= q50 <= q90)
    lower_bound, predicted_price, upper_bound = sorted([q10, q50, q90])

    # SHAP (baseline model only)
    shap_vals = explainer.shap_values(values)[0]
    shap_dict = {name: round(float(val), 2) for name, val in zip(FEATURE_NAMES, shap_vals)}

    return {
        "predicted_price":   round(predicted_price, 2),
        "lower_bound":       round(lower_bound, 2),
        "upper_bound":       round(upper_bound, 2),
        "shap_values":       shap_dict,
        "quantile_crossing": crossing,
        "feature_values":    feature_values,
        "nearest_amenities": nearest_amenities,
        "inferred_town":     town,
    }