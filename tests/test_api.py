"""HTTP layer: backend/main.py through FastAPI's TestClient."""
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

import backend.geocode as geocode
import backend.main as main

PROD_ORIGIN = "https://resaleradar-frontend.onrender.com"


@pytest.fixture(scope="module")
def client():
    return TestClient(main.app)


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


class TestPredict:
    def test_valid_request(self, client, predict_request):
        r = client.post("/predict", json=predict_request)
        assert r.status_code == 200
        body = r.json()
        assert body["lower_bound"] <= body["predicted_price"] <= body["upper_bound"]
        assert body["inferred_town"] == "ANG MO KIO"
        assert len(body["shap_values"]) == 69

    def test_with_overrides(self, client, predict_request):
        r = client.post("/predict", json={**predict_request, "feature_overrides": {"dist_nearest_mrt": 0.2}})
        assert r.status_code == 200
        assert r.json()["feature_values"]["dist_nearest_mrt"] == 0.2

    @pytest.mark.parametrize("missing", ["lat", "flat_type", "transaction_year"])
    def test_missing_field_is_422(self, client, predict_request, missing):
        body = {k: v for k, v in predict_request.items() if k != missing}
        r = client.post("/predict", json=body)
        assert r.status_code == 422

    def test_wrong_type_is_422(self, client, predict_request):
        r = client.post("/predict", json={**predict_request, "floor_area_sqm": "big"})
        assert r.status_code == 422

    def test_non_numeric_override_is_422(self, client, predict_request):
        r = client.post("/predict", json={**predict_request, "feature_overrides": {"dist_to_cbd": "far"}})
        assert r.status_code == 422

    def test_unknown_flat_type_is_500_with_detail(self, client, predict_request):
        r = client.post("/predict", json={**predict_request, "flat_type": "PENTHOUSE"})
        assert r.status_code == 500
        assert "PENTHOUSE" in r.json()["detail"]

    def test_get_not_allowed(self, client):
        assert client.get("/predict").status_code == 405


class TestMarketData:
    def test_success(self, client, monkeypatch):
        payload = {"town_medians": {"Bedok": 1}, "trend_labels": [], "trend_values": [],
                   "current_cpi": 1.0, "base_cpi": 1.0}
        monkeypatch.setattr(main, "get_market_data", lambda: payload)
        r = client.get("/market-data")
        assert r.status_code == 200
        assert r.json() == payload

    def test_failure_is_500(self, client, monkeypatch):
        def boom():
            raise RuntimeError("s3 unavailable")

        monkeypatch.setattr(main, "get_market_data", boom)
        r = client.get("/market-data")
        assert r.status_code == 500
        assert r.json()["detail"] == "s3 unavailable"


class TestGeocodeRoute:
    @pytest.mark.parametrize("q", ["a", "x" * 101])
    def test_query_length_validation(self, client, q):
        assert client.get("/geocode", params={"q": q}).status_code == 422

    def test_missing_query_is_422(self, client):
        assert client.get("/geocode").status_code == 422

    def test_passes_through_result(self, client, monkeypatch):
        monkeypatch.setattr(geocode, "_cached_search", lambda q: {"found": 0, "query": q})
        r = client.get("/geocode", params={"q": "bedok  north"})
        assert r.status_code == 200
        assert r.json() == {"found": 0, "query": "BEDOK NORTH"}

    def test_http_exception_status_is_preserved(self, client, monkeypatch):
        def unconfigured(q):
            raise HTTPException(status_code=503, detail="Geocoding is not configured")

        monkeypatch.setattr(geocode, "_cached_search", unconfigured)
        r = client.get("/geocode", params={"q": "bedok"})
        assert r.status_code == 503


class TestCors:
    def test_production_origin_allowed(self, client):
        r = client.get("/health", headers={"Origin": PROD_ORIGIN})
        assert r.headers.get("access-control-allow-origin") == PROD_ORIGIN

    def test_other_origin_not_allowed(self, client):
        r = client.get("/health", headers={"Origin": "https://evil.example"})
        assert "access-control-allow-origin" not in r.headers

    def test_preflight(self, client):
        r = client.options("/predict", headers={
            "Origin": PROD_ORIGIN,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        })
        assert r.status_code == 200
        assert r.headers["access-control-allow-origin"] == PROD_ORIGIN
