"""
Training/serving parity.

Feature logic is duplicated between backend/model.py (serving) and
lambda/refresh_data/features.py + retrain.py (training). These tests pin the
two sides together. Mismatches that exist today are marked
``xfail(strict=True)``: they show up as XFAIL in the report, and turn into a
failure (XPASS) once fixed, prompting removal of the marker.
"""
import numpy as np
import pandas as pd
import pytest
import xgboost as xgb

import backend.model as model
import features
import retrain
from backend.schemas import FLAT_MODELS, TOWNS
from conftest import MODELS_DIR, PROCESSED_DIR, RAW_DIR

GEO_COLS = [
    "dist_nearest_mrt", "num_mrt_within_1km", "num_mrt_within_2km",
    "dist_nearest_school", "num_schools_within_1km",
    "dist_nearest_primary_school", "num_primary_schools_within_1km",
    "dist_nearest_mall", "num_malls_within_2km",
    "dist_nearest_hawker", "num_hawkers_within_500m",
    "dist_to_cbd", "dist_nearest_expressway", "dist_nearest_bus_stop",
    "num_bus_stops_within_300m", "is_mature_estate",
]


@pytest.fixture(scope="module")
def raw_categories():
    df = pd.read_csv(RAW_DIR / "hdb_resale_transactions.csv", usecols=["town", "flat_model"])
    return sorted(df["town"].unique()), sorted(df["flat_model"].unique())


def _training_rows_covering(towns, flat_models) -> pd.DataFrame:
    """Minimal raw-style rows that include every town and flat model at least once."""
    n = max(len(towns), len(flat_models))
    rows = pd.DataFrame({
        "month": ["2024-05"] * n,
        "town": [towns[i % len(towns)] for i in range(n)],
        "flat_model": [flat_models[i % len(flat_models)] for i in range(n)],
        "flat_type": ["4 ROOM"] * n,
        "storey_range": ["04 TO 06"] * n,
        "floor_area_sqm": [90.0] * n,
        "remaining_lease": ["60 years 03 months"] * n,
        "resale_price_real": [500_000.0] * n,
    })
    for c in GEO_COLS:
        rows[c] = 1.0
    return rows


# ── Feature schema ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("name", ["xgb_geo_baseline", "xgb_geo_q10", "xgb_geo_q50", "xgb_geo_q90"])
def test_feature_names_match_trained_models(name):
    booster = xgb.Booster()
    booster.load_model(str(MODELS_DIR / f"{name}.json"))
    assert booster.feature_names == model.FEATURE_NAMES


def test_loaded_models_match_feature_names():
    for booster in (model.model_baseline, model.model_q10, model.model_q50, model.model_q90):
        assert booster.feature_names == model.FEATURE_NAMES


def test_towns_and_flat_models_are_sorted_like_get_dummies():
    assert TOWNS == sorted(TOWNS)
    assert FLAT_MODELS == sorted(FLAT_MODELS)


def test_schema_categories_match_training_data(raw_categories):
    towns, flat_models = raw_categories
    assert TOWNS == towns, "a town was added/removed in the data: update backend/schemas.py"
    assert FLAT_MODELS == flat_models, "a flat model was added/removed: update backend/schemas.py"


def test_build_features_column_order_matches_serving(raw_categories):
    towns, flat_models = raw_categories
    out = retrain.build_features(_training_rows_covering(towns, flat_models))
    assert list(out.drop(columns=["resale_price_real"]).columns) == model.FEATURE_NAMES


# ── Shared constants ──────────────────────────────────────────────────────────

def test_mature_estates_match():
    assert model.MATURE_ESTATES == set(features.MATURE_ESTATES)


def test_mature_estates_are_valid_towns():
    assert model.MATURE_ESTATES <= set(TOWNS)


def test_flat_type_encoding_matches():
    assert model.FLAT_TYPE_MAP == retrain.FLAT_TYPE_ORDER


def test_cbd_latitude_matches():
    assert model.CBD_LAT == features.CBD_LAT


@pytest.mark.xfail(strict=True, reason="KNOWN BUG: CBD longitude is 103.8511 in serving, 103.8513 in training")
def test_cbd_longitude_matches():
    assert model.CBD_LON == features.CBD_LON


# ── Distance maths ────────────────────────────────────────────────────────────

def test_haversine_implementations_agree():
    rng = np.random.default_rng(0)
    lats = rng.uniform(1.22, 1.47, 200)
    lons = rng.uniform(103.6, 104.05, 200)
    serving = model._haversine(1.3521, 103.8198, lats, lons)
    training = features._haversine_matrix(np.array([1.3521]), np.array([103.8198]), lats, lons)[0]
    np.testing.assert_allclose(serving, training, rtol=1e-9, atol=1e-9)


def test_mrt_temporal_filter_agrees():
    mrt = pd.read_csv(PROCESSED_DIR / "mrt_stations_geocoded.csv", parse_dates=["opening_date"])
    lat, lon = 1.354595, 103.769119  # Hume, opened 2025-02-28
    for year, month in [(2024, 6), (2025, 2), (2025, 3), (2026, 1)]:
        serving, _ = model._compute_geo_features(lat, lon, year, month)
        training = features._batched_distance_features(
            np.array([lat]), np.array([lon]), mrt, thresholds=[1, 2],
            transaction_dates=pd.Series([pd.Timestamp(year, month, 1)]), date_col="opening_date",
        )
        assert serving["dist_nearest_mrt"] == pytest.approx(training["dist_nearest"][0])
        assert serving["num_mrt_within_1km"] == training["count_within_1"][0]
        assert serving["num_mrt_within_2km"] == training["count_within_2"][0]


@pytest.mark.xfail(strict=True, reason=(
    "KNOWN BUG: serving counts only mainlevel_code == 'PRIMARY' as a primary school; "
    "training also counts 'MIXED LEVEL (P1-S4)' (e.g. Catholic High)"))
def test_primary_school_definition_agrees():
    schools = pd.read_csv(PROCESSED_DIR / "schools_geocoded.csv")
    mixed = schools[schools["mainlevel_code"] == "MIXED LEVEL (P1-S4)"].iloc[0]
    lat, lon = mixed["latitude"], mixed["longitude"]
    serving, _ = model._compute_geo_features(lat, lon, 2026, 1)
    primary = schools[schools["mainlevel_code"].isin(["PRIMARY", "MIXED LEVEL (P1-S4)"])]
    training = features._batched_distance_features(np.array([lat]), np.array([lon]), primary, thresholds=[1])
    assert serving["dist_nearest_primary_school"] == pytest.approx(training["dist_nearest"][0])


@pytest.mark.xfail(strict=True, reason=(
    "KNOWN BUG: serving includes any hawker whose status starts with 'Existing' regardless of "
    "completion_year; training only includes completion_year <= transaction year (or null)"))
def test_hawker_temporal_filter_agrees():
    hawkers = pd.read_csv(PROCESSED_DIR / "hawker_centres.csv")
    margaret = hawkers[hawkers["name"] == "Margaret Drive Hawker Centre"].iloc[0]  # built 2022
    lat, lon = margaret["latitude"], margaret["longitude"]
    serving, _ = model._compute_geo_features(lat, lon, 2018, 6)
    training = features._batched_distance_features(
        np.array([lat]), np.array([lon]), hawkers, thresholds=[0.5],
        transaction_dates=pd.Series([2018]), date_col="completion_year", allow_null_date=True,
    )
    assert serving["dist_nearest_hawker"] == pytest.approx(training["dist_nearest"][0])
