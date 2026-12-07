"""Lambda training and champion/challenger promotion: lambda/refresh_data/retrain.py."""
import json

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb

import retrain
from conftest import PROCESSED_DIR, RAW_DIR

BUCKET = "test-bucket"


# ── Parsing helpers ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("storey,expected", [
    ("01 TO 03", 2.0), ("10 TO 12", 11.0), ("49 TO 51", 50.0), ("01 TO 05", 3.0),
])
def test_extract_storey_midpoint(storey, expected):
    assert retrain.extract_storey_midpoint(storey) == expected


@pytest.mark.parametrize("bad", ["01-03", "", "TEN TO TWELVE"])
def test_extract_storey_midpoint_rejects_bad_input(bad):
    with pytest.raises((ValueError, IndexError)):
        retrain.extract_storey_midpoint(bad)


@pytest.mark.parametrize("lease,expected", [
    ("61 years 04 months", 61 + 4 / 12),
    ("62 years 01 month", 62 + 1 / 12),
    ("95 years", 95.0),
    ("70 years 00 months", 70.0),
])
def test_parse_remaining_lease(lease, expected):
    assert retrain.parse_remaining_lease(lease) == pytest.approx(expected)


def test_parse_remaining_lease_matches_every_format_in_raw_data():
    leases = pd.read_csv(RAW_DIR / "hdb_resale_transactions.csv", usecols=["remaining_lease"])
    parsed = leases["remaining_lease"].drop_duplicates().map(retrain.parse_remaining_lease)
    assert parsed.between(1, 99).all()


def test_mape():
    assert retrain._mape(np.array([100.0, 200.0]), np.array([100.0, 200.0])) == 0.0
    assert retrain._mape(np.array([100.0, 200.0]), np.array([110.0, 180.0])) == pytest.approx(10.0)


# ── build_features ────────────────────────────────────────────────────────────

def _synthetic_rows(n=6):
    df = pd.DataFrame({
        "month": ["2024-01", "2024-02", "2023-12", "2024-01", "2025-07", "2024-01"][:n],
        "town": ["BEDOK", "YISHUN", "BEDOK", "TAMPINES", "YISHUN", "BEDOK"][:n],
        "flat_model": ["Model A", "Improved", "Model A", "Standard", "Improved", "DBSS"][:n],
        "flat_type": ["4 ROOM", "3 ROOM", "5 ROOM", "EXECUTIVE", "2 ROOM", "MULTI-GENERATION"][:n],
        "storey_range": ["01 TO 03", "04 TO 06", "07 TO 09", "10 TO 12", "13 TO 15", "16 TO 18"][:n],
        "floor_area_sqm": np.linspace(60, 140, n),
        "remaining_lease": ["60 years 03 months"] * n,
        "resale_price_real": np.linspace(400_000, 900_000, n),
    })
    for c in ["dist_nearest_mrt", "num_mrt_within_1km", "num_mrt_within_2km", "dist_nearest_school",
              "num_schools_within_1km", "dist_nearest_primary_school", "num_primary_schools_within_1km",
              "dist_nearest_mall", "num_malls_within_2km", "dist_nearest_hawker", "num_hawkers_within_500m",
              "dist_to_cbd", "dist_nearest_expressway", "dist_nearest_bus_stop",
              "num_bus_stops_within_300m", "is_mature_estate"]:
        df[c] = 1.0
    return df


class TestBuildFeatures:
    def test_derived_columns(self):
        out = retrain.build_features(_synthetic_rows())
        assert list(out["year"]) == [2024, 2024, 2023, 2024, 2025, 2024]
        assert list(out["transaction_month"]) == [1, 2, 12, 1, 7, 1]
        assert list(out["storey_midpoint"]) == [2, 5, 8, 11, 14, 17]
        assert list(out["flat_type_encoded"]) == [4, 3, 5, 6, 2, 7]
        assert out["remaining_lease_years"].iloc[0] == pytest.approx(60.25)

    def test_dummies_and_target(self):
        out = retrain.build_features(_synthetic_rows())
        assert {"town_BEDOK", "town_YISHUN", "town_TAMPINES"} <= set(out.columns)
        assert out.filter(like="town_").sum(axis=1).eq(1).all()
        assert out.filter(like="flat_model_").sum(axis=1).eq(1).all()
        assert out.columns[-1] == "resale_price_real"

    def test_does_not_mutate_input(self):
        df = _synthetic_rows()
        before = df.copy()
        retrain.build_features(df)
        pd.testing.assert_frame_equal(df, before)

    def test_unknown_flat_type_becomes_nan(self):
        df = _synthetic_rows(1)
        df["flat_type"] = "PENTHOUSE"
        assert retrain.build_features(df)["flat_type_encoded"].isna().all()


# ── retrain_and_maybe_promote (training stubbed) ────────────────────────────

class _StubModel:
    def __init__(self, tag):
        self.tag = tag

    def save_model(self, path):
        with open(path, "w") as f:
            json.dump({"stub": self.tag}, f)


@pytest.fixture
def stub_training(monkeypatch):
    def install(candidate_mape):
        models = {"baseline": _StubModel("b"), 0.1: _StubModel("q10"),
                  0.5: _StubModel("q50"), 0.9: _StubModel("q90")}
        metrics = {"mape": candidate_mape, "rmse": 1.0, "baseline_mape": 1.0,
                   "baseline_rmse": 1.0, "trained_at": "now", "feature_count": 69}
        monkeypatch.setattr(retrain, "train_candidate", lambda bucket, key: (models, metrics))
    return install


MODEL_KEYS = {f"models/{n}" for n in retrain.MODEL_NAMES.values()}


class TestPromotion:
    def test_no_champion_promotes_first_model(self, fake_s3, stub_training):
        stub_training(4.0)
        result = retrain.retrain_and_maybe_promote(BUCKET)
        assert result["promoted"] is True
        assert result["champion_metrics"] is None
        assert fake_s3.keys(BUCKET) == MODEL_KEYS | {"models/metrics.json"}
        saved = json.loads(fake_s3.get_object(BUCKET, "models/metrics.json")["Body"].read())
        assert saved["mape"] == 4.0

    def test_better_candidate_is_promoted(self, fake_s3, stub_training):
        fake_s3.put_object(BUCKET, "models/metrics.json", json.dumps({"mape": 4.0}))
        stub_training(3.9)
        result = retrain.retrain_and_maybe_promote(BUCKET)
        assert result["promoted"] is True
        assert "beat champion" in result["reason"]
        assert MODEL_KEYS <= fake_s3.keys(BUCKET)
        saved = json.loads(fake_s3.get_object(BUCKET, "models/metrics.json")["Body"].read())
        assert saved["mape"] == 3.9

    @pytest.mark.parametrize("candidate", [4.0, 4.5])
    def test_equal_or_worse_candidate_is_rejected(self, fake_s3, stub_training, candidate):
        fake_s3.put_object(BUCKET, "models/metrics.json", json.dumps({"mape": 4.0}))
        stub_training(candidate)
        result = retrain.retrain_and_maybe_promote(BUCKET)
        assert result["promoted"] is False
        assert "did not beat" in result["reason"]
        assert fake_s3.keys(BUCKET) == {"models/metrics.json"}  # nothing overwritten
        saved = json.loads(fake_s3.get_object(BUCKET, "models/metrics.json")["Body"].read())
        assert saved["mape"] == 4.0

    def test_custom_prefix_is_isolated_from_live_models(self, fake_s3, stub_training):
        fake_s3.put_object(BUCKET, "models/metrics.json", json.dumps({"mape": 1.0}))
        stub_training(4.0)
        result = retrain.retrain_and_maybe_promote(BUCKET, model_prefix="models-test/")
        assert result["promoted"] is True  # no champion under models-test/
        assert all(k.startswith("models-test/") for k in fake_s3.keys(BUCKET) - {"models/metrics.json"})


# ── Real training on a small sample ──────────────────────────────────────────

@pytest.mark.slow
def test_train_candidate_on_sample(fake_s3, monkeypatch):
    path = PROCESSED_DIR / "features_with_geo.csv"
    if not path.exists():
        pytest.skip("data/processed/features_with_geo.csv is not present (gitignored)")
    df = pd.read_csv(path).sample(3000, random_state=0)
    fake_s3.put_csv(BUCKET, "processed-data/features_with_geo.csv", df)

    real_regressor = xgb.XGBRegressor

    def capped(**kwargs):
        kwargs["n_estimators"] = min(kwargs.get("n_estimators", 100), 60)
        return real_regressor(**kwargs)

    monkeypatch.setattr(retrain.xgb, "XGBRegressor", capped)

    models, metrics = retrain.train_candidate(BUCKET, "processed-data/features_with_geo.csv")
    assert set(models) == {"baseline", 0.1, 0.5, 0.9}
    assert set(metrics) == {"mape", "rmse", "baseline_mape", "baseline_rmse", "trained_at", "feature_count"}
    assert 0 < metrics["mape"] < 25
    assert metrics["feature_count"] == models[0.5].n_features_in_

    # Quantile models should roughly bracket each other on average.
    X = retrain.build_features(df).drop(columns=["resale_price_real"])
    p10, p50, p90 = (models[q].predict(X).mean() for q in (0.1, 0.5, 0.9))
    assert p10 < p50 < p90
