"""Lambda feature engineering: lambda/refresh_data/features.py."""
import numpy as np
import pandas as pd
import pytest

import features
from conftest import PROCESSED_DIR, RAW_DIR

BUCKET = "test-bucket"


# ── _haversine_matrix ─────────────────────────────────────────────────────────

class TestHaversineMatrix:
    def test_shape(self):
        out = features._haversine_matrix(np.zeros(3), np.zeros(3), np.zeros(5), np.zeros(5))
        assert out.shape == (3, 5)

    def test_diagonal_zero_and_symmetric(self):
        lats = np.array([1.30, 1.35, 1.40])
        lons = np.array([103.80, 103.85, 103.90])
        m = features._haversine_matrix(lats, lons, lats, lons)
        np.testing.assert_allclose(np.diag(m), 0.0, atol=1e-9)
        np.testing.assert_allclose(m, m.T, atol=1e-9)

    def test_empty_amenities(self):
        out = features._haversine_matrix(np.array([1.3]), np.array([103.8]), np.array([]), np.array([]))
        assert out.shape == (1, 0)


# ── _batched_distance_features ───────────────────────────────────────────────

def _amenities(lats, lons, **extra):
    return pd.DataFrame({"latitude": lats, "longitude": lons, **extra})


# 0.009 deg latitude is about 1.0 km.
KM = 0.008993


class TestBatchedDistanceFeatures:
    def test_nearest_and_counts(self):
        amen = _amenities([1.30 + 0.5 * KM, 1.30 + 1.5 * KM, 1.30 + 3 * KM], [103.8] * 3)
        out = features._batched_distance_features(np.array([1.30]), np.array([103.8]), amen, thresholds=[1, 2])
        assert out["dist_nearest"][0] == pytest.approx(0.5, rel=1e-3)
        assert out["count_within_1"][0] == 1
        assert out["count_within_2"][0] == 2

    def test_counts_use_strict_less_than(self):
        amen = _amenities([1.30], [103.8])
        out = features._batched_distance_features(np.array([1.30]), np.array([103.8]), amen, thresholds=[0])
        assert out["count_within_0"][0] == 0  # distance 0 is not < 0

    def test_empty_threshold_list(self):
        amen = _amenities([1.31], [103.8])
        out = features._batched_distance_features(np.array([1.30]), np.array([103.8]), amen, thresholds=[])
        assert set(out) == {"dist_nearest"}

    def test_date_filter_excludes_future_amenities(self):
        amen = _amenities([1.30, 1.30 + 2 * KM], [103.8, 103.8],
                          opened=pd.to_datetime(["2025-01-01", "2000-01-01"]))
        tx = pd.Series(pd.to_datetime(["2020-06-01", "2025-06-01"]))
        out = features._batched_distance_features(
            np.array([1.30, 1.30]), np.array([103.8, 103.8]), amen, thresholds=[1],
            transaction_dates=tx, date_col="opened",
        )
        assert out["dist_nearest"][0] == pytest.approx(2.0, rel=1e-3)   # only old one open
        assert out["dist_nearest"][1] == pytest.approx(0.0, abs=1e-9)   # new one open
        assert list(out["count_within_1"]) == [0, 1]

    def test_date_filter_is_inclusive_on_opening_day(self):
        amen = _amenities([1.30], [103.8], opened=pd.to_datetime(["2020-06-01"]))
        out = features._batched_distance_features(
            np.array([1.30]), np.array([103.8]), amen, thresholds=[1],
            transaction_dates=pd.Series(pd.to_datetime(["2020-06-01"])), date_col="opened",
        )
        assert out["count_within_1"][0] == 1

    def test_nothing_available_gives_nan(self):
        amen = _amenities([1.30], [103.8], opened=pd.to_datetime(["2030-01-01"]))
        out = features._batched_distance_features(
            np.array([1.30]), np.array([103.8]), amen, thresholds=[1],
            transaction_dates=pd.Series(pd.to_datetime(["2020-01-01"])), date_col="opened",
        )
        assert np.isnan(out["dist_nearest"][0])
        assert out["count_within_1"][0] == 0

    def test_null_dates_excluded_by_default_included_when_allowed(self):
        amen = _amenities([1.30], [103.8], built=[np.nan])
        kwargs = dict(lats=np.array([1.30]), lons=np.array([103.8]), amenity_df=amen, thresholds=[0.5],
                      transaction_dates=pd.Series([2020]), date_col="built")
        strict = features._batched_distance_features(**kwargs)
        lenient = features._batched_distance_features(**kwargs, allow_null_date=True)
        assert np.isnan(strict["dist_nearest"][0])
        assert lenient["dist_nearest"][0] == pytest.approx(0.0, abs=1e-9)
        assert lenient["count_within_0.5"][0] == 1

    def test_batching_gives_same_result(self, monkeypatch):
        rng = np.random.default_rng(1)
        lats, lons = rng.uniform(1.25, 1.45, 23), rng.uniform(103.65, 104.0, 23)
        amen = _amenities(rng.uniform(1.25, 1.45, 40), rng.uniform(103.65, 104.0, 40))
        whole = features._batched_distance_features(lats, lons, amen, thresholds=[1, 2])
        monkeypatch.setattr(features, "BATCH_SIZE", 4)
        chunked = features._batched_distance_features(lats, lons, amen, thresholds=[1, 2])
        for k in whole:
            np.testing.assert_array_equal(whole[k], chunked[k])

    def test_empty_transactions(self):
        amen = _amenities([1.30], [103.8])
        out = features._batched_distance_features(np.array([]), np.array([]), amen, thresholds=[1])
        assert len(out["dist_nearest"]) == 0
        assert len(out["count_within_1"]) == 0


# ── _apply_cpi_adjustment ────────────────────────────────────────────────────

def _cpi_frame(values: dict) -> pd.DataFrame:
    """values: {'2024Jan': 100.0, ...} -> data.gov.sg wide format."""
    return pd.DataFrame([{"DataSeries": "All Items", **values},
                         {"DataSeries": "    Food", **{k: 1.0 for k in values}}])


class TestCpiAdjustment:
    def _tx(self, months, prices):
        return pd.DataFrame({"transaction_date": pd.to_datetime(months), "resale_price": prices})

    def test_base_year_transaction_is_unchanged_when_cpi_flat(self):
        cpi = _cpi_frame({f"2024{m}": 100.0 for m in ["Jan", "Feb", "Mar"]})
        out = features._apply_cpi_adjustment(self._tx(["2024-02-01"], [500_000]), cpi)
        assert out["resale_price_real"].iloc[0] == pytest.approx(500_000)

    def test_deflates_by_ratio_to_2024_average(self):
        cpi = _cpi_frame({"2024Jan": 100.0, "2024Dec": 100.0, "2020Jan": 80.0})
        out = features._apply_cpi_adjustment(self._tx(["2020-01-01"], [400_000]), cpi)
        assert out["resale_price_real"].iloc[0] == pytest.approx(500_000)

    def test_na_values_are_ignored(self):
        cpi = _cpi_frame({"2024Jan": 100.0, "2024Feb": "na", "2024Mar": 102.0})
        out = features._apply_cpi_adjustment(self._tx(["2024-03-01"], [101_000]), cpi)
        # base = mean(100, 102) = 101; real = 101000 * 101 / 102
        assert out["resale_price_real"].iloc[0] == pytest.approx(101_000 * 101 / 102)

    def test_month_newer_than_cpi_uses_latest(self):
        cpi = _cpi_frame({"2024Jan": 100.0, "2025Jan": 110.0})
        out = features._apply_cpi_adjustment(self._tx(["2026-05-01"], [110_000]), cpi)
        assert out["cpi"].iloc[0] == 110.0
        assert out["resale_price_real"].iloc[0] == pytest.approx(100_000)

    def test_real_cpi_file_parses(self):
        cpi = pd.read_csv(RAW_DIR / "cpi.csv")
        out = features._apply_cpi_adjustment(self._tx(["2024-06-01", "2017-01-01"], [500_000, 400_000]), cpi)
        assert out["resale_price_real"].notna().all()
        # 2017 CPI was lower than 2024, so the real (2024$) price is higher.
        assert out["resale_price_real"].iloc[1] > 400_000


# ── rebuild_features_with_geo (end to end on fake S3) ───────────────────────

REFERENCE_FILES = [
    "geocoded_addresses.csv", "mrt_stations_geocoded.csv", "schools_geocoded.csv",
    "hawker_centres.csv", "malls_geocoded.csv", "expressway_coords.csv", "bus_stops.csv",
]


@pytest.fixture
def seeded_s3(fake_s3):
    raw = pd.read_csv(RAW_DIR / "hdb_resale_transactions.csv", nrows=40)
    ghost = raw.iloc[[0]].copy()
    ghost["block"] = "9999Z"
    ghost["street_name"] = "NOWHERE STREET"
    raw = pd.concat([raw, ghost], ignore_index=True)
    fake_s3.put_csv(BUCKET, "raw-data/hdb_resale_transactions.csv", raw)
    fake_s3.put_object(BUCKET, "raw-data/cpi.csv", (RAW_DIR / "cpi.csv").read_bytes())
    for name in REFERENCE_FILES:
        fake_s3.put_object(BUCKET, f"reference-data/{name}", (PROCESSED_DIR / name).read_bytes())
    return fake_s3


class TestRebuildFeaturesWithGeo:
    def test_writes_output_and_drops_unknown_address(self, seeded_s3):
        result = features.rebuild_features_with_geo(BUCKET)
        assert result["rows_dropped_unmatched_address"] == 1
        assert result["rows_written"] == 40
        out = seeded_s3.read_csv(BUCKET, "processed-data/features_with_geo.csv")
        assert len(out) == 40
        assert "NOWHERE STREET" not in set(out["street_name"])

    def test_output_has_all_training_columns(self, seeded_s3):
        features.rebuild_features_with_geo(BUCKET)
        out = seeded_s3.read_csv(BUCKET, "processed-data/features_with_geo.csv")
        expected = {
            "dist_nearest_mrt", "num_mrt_within_1km", "num_mrt_within_2km",
            "dist_nearest_school", "num_schools_within_1km",
            "dist_nearest_primary_school", "num_primary_schools_within_1km",
            "dist_nearest_mall", "num_malls_within_2km", "dist_nearest_hawker",
            "num_hawkers_within_500m", "dist_to_cbd", "dist_nearest_expressway",
            "dist_nearest_bus_stop", "num_bus_stops_within_300m", "is_mature_estate",
            "resale_price_real", "cpi",
        }
        assert expected <= set(out.columns)
        assert out[sorted(expected)].notna().all().all()

    def test_feature_values_are_sane(self, seeded_s3):
        features.rebuild_features_with_geo(BUCKET)
        out = seeded_s3.read_csv(BUCKET, "processed-data/features_with_geo.csv")
        assert (out["town"] == "ANG MO KIO").all()  # first rows of the raw file
        assert (out["is_mature_estate"] == 1).all()
        assert out["dist_to_cbd"].between(5, 15).all()
        assert (out["num_mrt_within_2km"] >= out["num_mrt_within_1km"]).all()
        assert (out["resale_price_real"] > out["resale_price"]).all()  # 2017 prices inflated to 2024$

    def test_missing_input_file_raises(self, fake_s3):
        with pytest.raises(Exception):
            features.rebuild_features_with_geo(BUCKET)
