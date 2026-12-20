"""OneMap geocoding proxy: backend/geocode.py."""
import io
import json
import time
import urllib.error
from email.message import Message

import pytest
from fastapi import HTTPException

import backend.geocode as geocode


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        return None


def _http_error(code):
    return urllib.error.HTTPError("https://onemap", code, "err", Message(), None)


@pytest.fixture(autouse=True)
def reset_state(monkeypatch):
    geocode._token.update(value=None, expires_at=0.0)
    geocode._cached_search.cache_clear()
    monkeypatch.setenv("ONEMAP_EMAIL", "a@example.com")
    monkeypatch.setenv("ONEMAP_PASSWORD", "pw")
    yield
    geocode._token.update(value=None, expires_at=0.0)
    geocode._cached_search.cache_clear()


@pytest.fixture
def onemap(monkeypatch):
    """
    Fake OneMap. `login` and `search` are lists of scripted results (dict -> JSON
    response, Exception -> raised). Records every request made.
    """
    state = {"login": [], "search": [], "requests": []}

    def fake_urlopen(req, timeout=None):
        state["requests"].append(req)
        queue = state["login"] if "getToken" in req.full_url else state["search"]
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return FakeResponse(json.dumps(item).encode())

    monkeypatch.setattr(geocode.urllib.request, "urlopen", fake_urlopen)
    return state


def _token_response(token="tok1", ttl=3 * 24 * 3600):
    return {"access_token": token, "expiry_timestamp": str(time.time() + ttl)}


RESULT = {"found": 1, "results": [{"ADDRESS": "406 ANG MO KIO AVE 10", "LATITUDE": "1.36", "LONGITUDE": "103.85"}]}


class TestToken:
    def test_missing_credentials_is_503(self, monkeypatch, onemap):
        monkeypatch.delenv("ONEMAP_PASSWORD")
        with pytest.raises(HTTPException) as exc:
            geocode._get_token()
        assert exc.value.status_code == 503
        assert onemap["requests"] == []

    def test_login_failure_is_502(self, onemap):
        onemap["login"] = [_http_error(401)]
        with pytest.raises(HTTPException) as exc:
            geocode._get_token()
        assert exc.value.status_code == 502

    def test_malformed_login_response_is_502(self, onemap):
        onemap["login"] = [{"unexpected": True}]
        with pytest.raises(HTTPException) as exc:
            geocode._get_token()
        assert exc.value.status_code == 502

    def test_login_sends_credentials(self, onemap):
        onemap["login"] = [_token_response()]
        geocode._get_token()
        req = onemap["requests"][0]
        assert req.get_method() == "POST"
        assert json.loads(req.data) == {"email": "a@example.com", "password": "pw"}

    def test_token_is_cached(self, onemap):
        onemap["login"] = [_token_response("tok1")]
        assert geocode._get_token() == "tok1"
        assert geocode._get_token() == "tok1"
        assert len(onemap["requests"]) == 1

    def test_token_refreshed_within_margin_of_expiry(self, onemap):
        # Expires in 1h, inside the 6h refresh margin -> logs in again.
        onemap["login"] = [_token_response("old", ttl=3600), _token_response("new")]
        assert geocode._get_token() == "old"
        assert geocode._get_token() == "new"

    def test_force_refresh(self, onemap):
        onemap["login"] = [_token_response("a"), _token_response("b")]
        geocode._get_token()
        assert geocode._get_token(force_refresh=True) == "b"


class TestGeocodeEndpointFunction:
    def test_success_and_query_normalisation(self, onemap):
        onemap["login"] = [_token_response("tok1")]
        onemap["search"] = [RESULT]
        assert geocode.geocode("  406   ang mo kio\tave 10 ") == RESULT
        search_req = onemap["requests"][1]
        assert "searchVal=406+ANG+MO+KIO+AVE+10" in search_req.full_url
        assert "returnGeom=Y" in search_req.full_url
        assert search_req.get_header("Authorization") == "tok1"

    def test_results_are_cached_by_normalised_query(self, onemap):
        onemap["login"] = [_token_response()]
        onemap["search"] = [RESULT]
        geocode.geocode("406 ang mo kio ave 10")
        geocode.geocode("406  ANG MO KIO AVE 10")  # same after normalisation
        assert len(onemap["requests"]) == 2  # one login + one search

    def test_401_relogs_in_and_retries_once(self, onemap):
        onemap["login"] = [_token_response("stale"), _token_response("fresh")]
        onemap["search"] = [_http_error(401), RESULT]
        assert geocode.geocode("bedok") == RESULT
        last = onemap["requests"][-1]
        assert last.get_header("Authorization") == "fresh"

    def test_second_401_is_502(self, onemap):
        onemap["login"] = [_token_response("a"), _token_response("b")]
        onemap["search"] = [_http_error(401), _http_error(401)]
        with pytest.raises(HTTPException) as exc:
            geocode.geocode("bedok")
        assert exc.value.status_code == 502

    def test_rate_limit_is_429(self, onemap):
        onemap["login"] = [_token_response()]
        onemap["search"] = [_http_error(429)]
        with pytest.raises(HTTPException) as exc:
            geocode.geocode("bedok")
        assert exc.value.status_code == 429

    def test_network_error_is_502(self, onemap):
        onemap["login"] = [_token_response()]
        onemap["search"] = [urllib.error.URLError("timeout")]
        with pytest.raises(HTTPException) as exc:
            geocode.geocode("bedok")
        assert exc.value.status_code == 502

    def test_failures_are_not_cached(self, onemap):
        onemap["login"] = [_token_response()]
        onemap["search"] = [urllib.error.URLError("timeout"), RESULT]
        with pytest.raises(HTTPException):
            geocode.geocode("bedok")
        assert geocode.geocode("bedok") == RESULT

    def test_missing_credentials_propagates_503(self, monkeypatch, onemap):
        monkeypatch.delenv("ONEMAP_EMAIL")
        with pytest.raises(HTTPException) as exc:
            geocode.geocode("bedok")
        assert exc.value.status_code == 503
