"""Market Explorer data: backend/market.py."""
import pandas as pd
import pytest

import backend.market as market
from conftest import RAW_DIR

BUCKET = market.S3_BUCKET


@pytest.fixture(autouse=True)
def clear_cache():
    market.get_market_data.cache_clear()
    yield
    market.get_market_data.cache_clear()


def _cpi(values: dict, series="All Items") -> pd.DataFrame:
    return pd.DataFrame([{"DataSeries": series, **values},
                         {"DataSeries": "    Food", **{k: 50.0 for k in values}}])


@pytest.fixture
def seeded(fake_s3):
    tx = pd.DataFrame({
        "month": ["2024-01", "2024-01", "2024-02", "2024-02", "2023-12"],
        "town": ["BEDOK", "BEDOK", "KALLANG/WHAMPOA", "BEDOK", "KALLANG/WHAMPOA"],
        "resale_price": [400_049, 500_000, 800_000, 600_000, 700_000],
    })
    fake_s3.put_csv(BUCKET, "raw-data/hdb_resale_transactions.csv", tx)
    fake_s3.put_csv(BUCKET, "raw-data/cpi.csv",
                    _cpi({"2025Jan": "na", "2024Dec": 104.0, "2024Jun": 100.0, "2024Jan": 96.0}))
    return fake_s3


@pytest.mark.parametrize("raw,expected", [
    ("ANG MO KIO", "Ang Mo Kio"),
    ("KALLANG/WHAMPOA", "Kallang/Whampoa"),
    ("CENTRAL AREA", "Central Area"),
])
def test_title_case(raw, expected):
    assert market._toTitleCase(raw) == expected


class TestComputeBaseCpi:
    def test_averages_2024_only(self):
        cpi = _cpi({"2023Dec": 1.0, "2024Jan": 100.0, "2024Dec": 102.0, "2025Jan": 999.0})
        assert market._compute_base_cpi(cpi) == pytest.approx(101.0)

    def test_skips_na(self):
        cpi = _cpi({"2024Jan": 100.0, "2024Feb": "na", "2024Mar": 104.0})
        assert market._compute_base_cpi(cpi) == pytest.approx(102.0)

    def test_matches_training_base_on_real_file(self):
        # Serving and training must deflate against the same base.
        import features
        cpi = pd.read_csv(RAW_DIR / "cpi.csv")
        tx = pd.DataFrame({"transaction_date": pd.to_datetime(["2024-01-01"]), "resale_price": [1.0]})
        out = features._apply_cpi_adjustment(tx, cpi)
        training_base = out["resale_price_real"].iloc[0] * out["cpi"].iloc[0]
        assert market._compute_base_cpi(cpi) == pytest.approx(training_base)


class TestGetMarketData:
    def test_town_medians(self, seeded):
        data = market.get_market_data()
        # BEDOK median of 400049, 500000, 600000 = 500000; KALLANG median = 750000.
        assert data["town_medians"] == {"Kallang/Whampoa": 750_000, "Bedok": 500_000}
        assert list(data["town_medians"]) == ["Kallang/Whampoa", "Bedok"]  # sorted desc

    def test_medians_rounded_to_hundred(self, fake_s3, seeded):
        tx = pd.DataFrame({"month": ["2024-01"], "town": ["BEDOK"], "resale_price": [432_149]})
        fake_s3.put_csv(BUCKET, "raw-data/hdb_resale_transactions.csv", tx)
        data = market.get_market_data()
        assert data["town_medians"]["Bedok"] == 432_100
        assert data["trend_values"] == [432_100]

    def test_trend_is_chronological(self, seeded):
        data = market.get_market_data()
        assert data["trend_labels"] == ["2023-12", "2024-01", "2024-02"]
        assert data["trend_values"] == [700_000, 450_000, 700_000]
        assert all(isinstance(v, int) for v in data["trend_values"])

    def test_cpi_values(self, seeded):
        data = market.get_market_data()
        assert data["current_cpi"] == 104.0          # latest non-"na" (first column is newest)
        assert data["base_cpi"] == pytest.approx(100.0)  # mean of 2024 values

    def test_result_is_cached(self, seeded):
        first = market.get_market_data()
        seeded.objects.clear()  # would fail if it re-read S3
        assert market.get_market_data() is first

    def test_missing_all_items_row_raises(self, seeded):
        seeded.put_csv(BUCKET, "raw-data/cpi.csv", _cpi({"2024Jan": 100.0}, series="Food"))
        with pytest.raises(IndexError):
            market.get_market_data()

    def test_missing_s3_file_raises(self, fake_s3):
        with pytest.raises(Exception):
            market.get_market_data()
