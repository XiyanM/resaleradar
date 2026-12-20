"""Block profile builder: backend/blocks.py."""
import json

import pandas as pd
import pytest

from backend.blocks import build_block_profiles
from conftest import RAW_DIR

COLUMNS = ["block", "street_name", "flat_type", "flat_model", "floor_area_sqm", "lease_commence_date"]


def _tx(rows):
    return pd.DataFrame(rows, columns=COLUMNS)


@pytest.fixture
def profiles():
    rows = (
        # Block 1: two 4-room combos (91 sqm more common), one 3-room combo.
        [("1", "MAIN RD", "4 ROOM", "Model A", 91.0, 2010)] * 3
        + [("1", "MAIN RD", "4 ROOM", "Model A", 89.0, 2010)] * 2
        + [("1", "MAIN RD", "3 ROOM", "Model A", 67.0, 2010)]
        # Block 1A on the same street is a different block.
        + [("1A", "MAIN RD", "5 ROOM", "Improved", 110.0, 2015)]
        # Same block number on another street is a different block too.
        + [("1", "SIDE ST", "4 ROOM", "Simplified", 84.0, 1985)]
        # Block 9 has two lease years; 1966 is the most common.
        + [("9", "OLD RD", "3 ROOM", "Standard", 60.0, 1966)] * 2
        + [("9", "OLD RD", "3 ROOM", "Standard", 60.0, 1981)]
    )
    return build_block_profiles(_tx(rows))


class TestBuildBlockProfiles:
    def test_one_profile_per_block_and_street(self, profiles):
        assert set(profiles) == {("1", "MAIN RD"), ("1A", "MAIN RD"), ("1", "SIDE ST"), ("9", "OLD RD")}

    def test_combinations_sorted_by_count_descending(self, profiles):
        assert profiles[("1", "MAIN RD")]["flat_types"]["4 ROOM"] == [
            {"flat_model": "Model A", "floor_area_sqm": 91.0, "count": 3},
            {"flat_model": "Model A", "floor_area_sqm": 89.0, "count": 2},
        ]

    def test_flat_types_kept_separate(self, profiles):
        assert set(profiles[("1", "MAIN RD")]["flat_types"]) == {"4 ROOM", "3 ROOM"}
        assert profiles[("1", "MAIN RD")]["flat_types"]["3 ROOM"] == [
            {"flat_model": "Model A", "floor_area_sqm": 67.0, "count": 1},
        ]

    def test_same_block_number_on_other_street_not_merged(self, profiles):
        assert profiles[("1", "SIDE ST")]["lease_commence_date"] == 1985
        assert list(profiles[("1", "SIDE ST")]["flat_types"]) == ["4 ROOM"]

    def test_several_lease_years_keeps_most_common_and_records_all(self, profiles):
        p = profiles[("9", "OLD RD")]
        assert p["lease_commence_date"] == 1966
        assert p["lease_commence_dates"] == [1966, 1981]

    def test_single_lease_year(self, profiles):
        assert profiles[("1A", "MAIN RD")]["lease_commence_dates"] == [2015]

    def test_lease_tie_prefers_later_year(self):
        p = build_block_profiles(_tx([
            ("5", "X RD", "4 ROOM", "Model A", 90.0, 1990),
            ("5", "X RD", "4 ROOM", "Model A", 90.0, 1995),
        ]))
        assert p[("5", "X RD")]["lease_commence_date"] == 1995

    def test_count_ties_ordered_by_model_then_area(self):
        p = build_block_profiles(_tx([
            ("5", "X RD", "4 ROOM", "Model A", 92.0, 2000),
            ("5", "X RD", "4 ROOM", "Improved", 95.0, 2000),
            ("5", "X RD", "4 ROOM", "Model A", 90.0, 2000),
        ]))
        combos = p[("5", "X RD")]["flat_types"]["4 ROOM"]
        assert [(c["flat_model"], c["floor_area_sqm"]) for c in combos] == [
            ("Improved", 95.0), ("Model A", 90.0), ("Model A", 92.0),
        ]

    def test_rows_with_missing_values_ignored(self):
        p = build_block_profiles(_tx([
            ("5", "X RD", "4 ROOM", "Model A", 90.0, 2000),
            ("5", "X RD", "4 ROOM", None, 90.0, 2000),
            ("6", "X RD", "4 ROOM", "Model A", None, 2000),
        ]))
        assert set(p) == {("5", "X RD")}
        assert p[("5", "X RD")]["flat_types"]["4 ROOM"][0]["count"] == 1

    def test_extra_columns_ignored(self):
        df = _tx([("5", "X RD", "4 ROOM", "Model A", 90.0, 2000)])
        df["town"] = "BEDOK"
        df["resale_price"] = 500000
        assert set(build_block_profiles(df)) == {("5", "X RD")}

    def test_missing_column_raises(self):
        with pytest.raises(ValueError, match="flat_model"):
            build_block_profiles(_tx([]).drop(columns=["flat_model"]))

    def test_empty_input_gives_no_profiles(self):
        assert build_block_profiles(_tx([])) == {}

    def test_values_are_json_serialisable_python_types(self, profiles):
        p = profiles[("1", "MAIN RD")]
        json.dumps(p)
        assert type(p["lease_commence_date"]) is int
        combo = p["flat_types"]["4 ROOM"][0]
        assert type(combo["floor_area_sqm"]) is float
        assert type(combo["count"]) is int


class TestRealSnapshot:
    """Hand-checked blocks from the committed data/raw/hdb_resale_transactions.csv."""

    @pytest.fixture(scope="class")
    def real(self):
        tx = pd.read_csv(RAW_DIR / "hdb_resale_transactions.csv", usecols=COLUMNS)
        return build_block_profiles(tx)

    def test_every_block_has_a_profile(self, real):
        tx = pd.read_csv(RAW_DIR / "hdb_resale_transactions.csv", usecols=["block", "street_name"])
        assert len(real) == len(tx.drop_duplicates())

    def test_138b_yuan_ching_rd(self, real):
        p = real[("138B", "YUAN CHING RD")]
        assert p["lease_commence_dates"] == [2014]
        four_room = p["flat_types"]["4 ROOM"]
        assert [(c["flat_model"], c["floor_area_sqm"]) for c in four_room] == [("DBSS", 91.0), ("DBSS", 89.0)]
        assert four_room[0]["count"] >= four_room[1]["count"]

    def test_37_teban_gdns_rd_has_two_lease_years(self, real):
        p = real[("37", "TEBAN GDNS RD")]
        assert p["lease_commence_date"] == 1966
        assert p["lease_commence_dates"] == [1966, 1981]
