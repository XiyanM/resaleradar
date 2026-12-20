"""Backend feature computation: backend/model.py helpers."""
import numpy as np
import pandas as pd
import pytest

import backend.model as model
from backend.schemas import FLAT_MODELS, TOWNS
from conftest import PROCESSED_DIR

GEO_KEYS = {
    "dist_nearest_mrt", "num_mrt_within_1km", "num_mrt_within_2km",
    "dist_nearest_school", "num_schools_within_1km",
    "dist_nearest_primary_school", "num_primary_schools_within_1km",
    "dist_nearest_mall", "num_malls_within_2km",
    "dist_nearest_hawker", "num_hawkers_within_500m",
    "dist_nearest_bus_stop", "num_bus_stops_within_300m",
    "dist_nearest_expressway", "dist_to_cbd",
}

AMK_406 = (1.36200453938712, 103.853879910407)   # Blk 406 Ang Mo Kio Ave 10
_mrt_rows = pd.read_csv(PROCESSED_DIR / "mrt_stations_geocoded.csv")
_hume = _mrt_rows[_mrt_rows["station_name"] == "Hume"].iloc[0]
HUME = (float(_hume["latitude"]), float(_hume["longitude"]))  # opened 2025-02-28


# ── _haversine ────────────────────────────────────────────────────────────────

class TestHaversine:
    def test_zero_distance_to_self(self):
        d = model._haversine(1.3, 103.8, np.array([1.3]), np.array([103.8]))
        assert d[0] == pytest.approx(0.0, abs=1e-9)

    def test_known_distance_raffles_to_changi_airport(self):
        # Raffles Place -> Changi Airport is roughly 17-18 km as the crow flies.
        d = model._haversine(1.2830, 103.8511, np.array([1.3644]), np.array([103.9915]))[0]
        assert 17.0 < d < 18.5

    def test_one_degree_latitude_is_about_111km(self):
        d = model._haversine(0.0, 103.8, np.array([1.0]), np.array([103.8]))[0]
        assert d == pytest.approx(111.19, rel=1e-3)

    def test_symmetric(self):
        a = model._haversine(1.30, 103.80, np.array([1.40]), np.array([103.95]))[0]
        b = model._haversine(1.40, 103.95, np.array([1.30]), np.array([103.80]))[0]
        assert a == pytest.approx(b)

    def test_vectorised_over_many_points(self):
        lats = np.array([1.30, 1.31, 1.32])
        lons = np.array([103.80, 103.80, 103.80])
        d = model._haversine(1.30, 103.80, lats, lons)
        assert d.shape == (3,)
        assert np.all(np.diff(d) > 0)

    def test_empty_input_returns_empty(self):
        d = model._haversine(1.3, 103.8, np.array([]), np.array([]))
        assert d.shape == (0,)


# ── _infer_town ───────────────────────────────────────────────────────────────

class TestInferTown:
    def test_exact_block_coordinates(self):
        assert model._infer_town(*AMK_406) == "ANG MO KIO"

    @pytest.mark.parametrize("block,street,expected", [
        ("406", "ANG MO KIO AVE 10", "ANG MO KIO"),
    ])
    def test_matches_lookup_table(self, block, street, expected):
        bt = model._block_town
        row = bt[(bt["block"].astype(str) == block) & (bt["street_name"] == street)].iloc[0]
        assert model._infer_town(row["latitude"], row["longitude"]) == expected

    def test_random_sample_of_blocks_round_trips(self):
        # Every geocoded block with a known town should infer its own town
        # (unless another block sits at the identical coordinate).
        sample = model._block_town.dropna(subset=["town"]).sample(50, random_state=0)
        for _, r in sample.iterrows():
            assert model._infer_town(r["latitude"], r["longitude"]) == r["town"]

    def test_far_away_point_still_returns_a_town(self):
        # A point in the sea snaps to the nearest block rather than failing.
        assert model._infer_town(1.20, 104.10) in set(TOWNS)


# ── find_block_profile ────────────────────────────────────────────────────────

def _coords(block, street):
    bt = model._block_town
    row = bt[(bt["block"].astype(str) == block) & (bt["street_name"] == street)].iloc[0]
    return float(row["latitude"]), float(row["longitude"])


def _north(lat, lon, metres):
    return lat + metres / 111_195, lon


class TestFindBlockProfile:
    def test_every_block_matches_itself_at_its_own_coordinates(self):
        bt = model._block_town
        for blk, street, lat, lon in bt[["block", "street_name", "latitude", "longitude"]].itertuples(index=False):
            p = model.find_block_profile(lat, lon, str(blk))
            assert p is not None, (blk, street)
            assert (p["block"], p["street_name"]) == (str(blk), street)

    @pytest.mark.parametrize("block,street,other_street", [
        ("17", "TIONG BAHRU RD", "SENG POH RD"),    # 38 m apart
        ("17", "SENG POH RD", "TIONG BAHRU RD"),
        ("28", "JLN BT MERAH", "HOY FATT RD"),      # 58 m apart
        ("28", "HOY FATT RD", "JLN BT MERAH"),
    ])
    def test_same_number_on_nearby_street_picks_nearest(self, block, street, other_street):
        p = model.find_block_profile(*_coords(block, street), block)
        assert p["street_name"] == street

    def test_block_number_separates_neighbours(self):
        # 138A-D Yuan Ching Rd sit ~55 m apart; the number decides.
        lat, lon = _coords("138B", "YUAN CHING RD")
        assert model.find_block_profile(lat, lon, "138A")["block"] == "138A"
        assert model.find_block_profile(lat, lon, "138B")["block"] == "138B"

    def test_identical_coordinates_separated_by_number(self):
        lat, lon = _coords("1", "BEACH RD")
        assert model.find_block_profile(lat, lon, "3")["block"] == "3"
        assert model.find_block_profile(lat, lon, "1")["block"] == "1"

    def test_profile_contents(self):
        p = model.find_block_profile(*_coords("138B", "YUAN CHING RD"), "138B")
        assert p["distance_m"] == pytest.approx(0.0, abs=0.1)
        assert p["lease_commence_date"] == 2014
        assert [(c["flat_model"], c["floor_area_sqm"]) for c in p["flat_types"]["4 ROOM"]] == [
            ("DBSS", 91.0), ("DBSS", 89.0),
        ]

    def test_case_and_whitespace_insensitive(self):
        lat, lon = _coords("138B", "YUAN CHING RD")
        assert model.find_block_profile(lat, lon, " 138b ")["block"] == "138B"

    def test_wrong_number_at_right_place_is_none(self):
        assert model.find_block_profile(*AMK_406, "999Z") is None

    def test_within_max_distance_matches(self):
        p = model.find_block_profile(*_north(*AMK_406, 100), "406")
        assert p["street_name"] == "ANG MO KIO AVE 10"
        assert p["distance_m"] == pytest.approx(100, abs=1)

    def test_beyond_max_distance_is_none(self):
        # No other block 406 is within 200 m of this point.
        assert model.find_block_profile(*_north(*AMK_406, 200), "406") is None


# ── _compute_geo_features ────────────────────────────────────────────────────

class TestComputeGeoFeatures:
    def test_returns_all_features_and_amenities(self):
        geo, amenities = model._compute_geo_features(*AMK_406, 2026, 3)
        assert set(geo) == GEO_KEYS
        assert set(amenities) == {"mrt", "school", "hawker", "mall"}
        for v in geo.values():
            assert v >= 0

    def test_known_nearest_amenities_for_amk_block(self):
        _, amenities = model._compute_geo_features(*AMK_406, 2026, 3)
        assert amenities["mrt"]["name"] == "Ang Mo Kio"
        assert amenities["mall"]["name"] == "AMK Hub"

    def test_counts_are_consistent(self):
        geo, _ = model._compute_geo_features(*AMK_406, 2026, 3)
        assert geo["num_mrt_within_2km"] >= geo["num_mrt_within_1km"]
        assert geo["num_schools_within_1km"] >= geo["num_primary_schools_within_1km"]
        assert geo["dist_nearest_primary_school"] >= geo["dist_nearest_school"]

    def test_mrt_temporal_filter_excludes_unopened_station(self):
        # Standing on Hume station: before it opened, it must not count.
        before, a_before = model._compute_geo_features(*HUME, 2024, 6)
        after, a_after = model._compute_geo_features(*HUME, 2025, 3)
        assert after["dist_nearest_mrt"] == pytest.approx(0.0, abs=1e-6)
        assert a_after["mrt"]["name"] == "Hume"
        assert before["dist_nearest_mrt"] > 0.5
        assert a_before["mrt"]["name"] != "Hume"
        assert after["num_mrt_within_1km"] == before["num_mrt_within_1km"] + 1

    def test_mrt_filter_uses_first_of_month(self):
        # Transaction dates are the 1st of the month; Hume opened 28 Feb 2025,
        # so a Feb-2025 transaction (2025-02-01) predates it.
        feb, _ = model._compute_geo_features(*HUME, 2025, 2)
        mar, _ = model._compute_geo_features(*HUME, 2025, 3)
        assert feb["dist_nearest_mrt"] > 0.5
        assert mar["dist_nearest_mrt"] == pytest.approx(0.0, abs=1e-6)

    def test_no_stations_open_falls_back_to_sentinel(self):
        # The first MRT stations opened in Nov 1987.
        geo, amenities = model._compute_geo_features(*AMK_406, 1985, 1)
        assert geo["dist_nearest_mrt"] == 99.0
        assert geo["num_mrt_within_1km"] == 0
        assert geo["num_mrt_within_2km"] == 0
        assert amenities["mrt"] == {"name": None, "lat": None, "lon": None}

    def test_dist_to_cbd_at_cbd_is_zero(self):
        geo, _ = model._compute_geo_features(model.CBD_LAT, model.CBD_LON, 2026, 1)
        assert geo["dist_to_cbd"] == pytest.approx(0.0, abs=1e-9)

    def test_empty_hawker_set_falls_back(self, monkeypatch):
        monkeypatch.setattr(model, "_hawkers", model._hawkers.iloc[0:0])
        geo, amenities = model._compute_geo_features(*AMK_406, 2026, 1)
        assert geo["dist_nearest_hawker"] == 99.0
        assert geo["num_hawkers_within_500m"] == 0
        assert amenities["hawker"]["name"] is None

    def test_hawker_not_yet_built_is_excluded(self, monkeypatch):
        hawkers = pd.DataFrame({
            "name": ["Old", "Future"],
            "latitude": [1.40, AMK_406[0]],
            "longitude": [103.90, AMK_406[1]],
            "status": ["Existing", "Under construction"],
            "completion_year": [1980.0, 2030.0],
        })
        monkeypatch.setattr(model, "_hawkers", hawkers)
        geo, amenities = model._compute_geo_features(*AMK_406, 2026, 1)
        assert amenities["hawker"]["name"] == "Old"
        geo, amenities = model._compute_geo_features(*AMK_406, 2030, 1)
        assert amenities["hawker"]["name"] == "Future"
        assert geo["num_hawkers_within_500m"] == 1


# ── _expand_categoricals ──────────────────────────────────────────────────────

class TestExpandCategoricals:
    def test_one_hot_sets_exactly_one_flag(self):
        out = model._expand_categoricals({"town": "BEDOK", "flat_model": "Model A", "x": 1})
        town_flags = {k: v for k, v in out.items() if k.startswith("town_")}
        model_flags = {k: v for k, v in out.items() if k.startswith("flat_model_")}
        assert len(town_flags) == len(TOWNS)
        assert len(model_flags) == len(FLAT_MODELS)
        assert sum(town_flags.values()) == 1 and out["town_BEDOK"] == 1
        assert sum(model_flags.values()) == 1 and out["flat_model_Model A"] == 1
        assert out["x"] == 1

    def test_raw_keys_removed(self):
        out = model._expand_categoricals({"town": "BEDOK", "flat_model": "Model A"})
        assert "town" not in out and "flat_model" not in out

    def test_unknown_categories_give_all_zeros(self):
        out = model._expand_categoricals({"town": "TENGAH", "flat_model": "Shophouse"})
        assert sum(v for k, v in out.items() if k.startswith("town_")) == 0
        assert sum(v for k, v in out.items() if k.startswith("flat_model_")) == 0

    def test_case_sensitive(self):
        # Towns are upper case in the training data; lower case does not match.
        out = model._expand_categoricals({"town": "bedok", "flat_model": "model a"})
        assert out["town_BEDOK"] == 0
        assert out["flat_model_Model A"] == 0
