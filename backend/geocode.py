import json
import logging
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from functools import lru_cache

from fastapi import APIRouter, HTTPException, Query

logger = logging.getLogger(__name__)

router = APIRouter()

ONEMAP_BASE = "https://www.onemap.gov.sg"

# Log in before the token expires.
TOKEN_REFRESH_MARGIN_SECONDS = 6 * 3600

REQUEST_HEADERS = {"User-Agent": "ResaleRadar-Backend/1.0 (+https://github.com/XiyanM/resaleradar)"}

_token_lock = threading.Lock()
_token = {"value": None, "expires_at": 0.0}


def _login() -> None:
    """Exchange the stored email + password for a fresh token and cache it."""
    email = os.environ.get("ONEMAP_EMAIL")
    password = os.environ.get("ONEMAP_PASSWORD")
    if not email or not password:
        logger.error("ONEMAP_EMAIL / ONEMAP_PASSWORD are not set")
        raise HTTPException(status_code=503, detail="Geocoding is not configured")

    body = json.dumps({"email": email, "password": password}).encode()
    req = urllib.request.Request(
        f"{ONEMAP_BASE}/api/auth/post/getToken",
        data=body,
        headers={**REQUEST_HEADERS, "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read())
        _token["value"] = data["access_token"]
        _token["expires_at"] = float(data["expiry_timestamp"])
    except Exception as exc:
        logger.error("OneMap login failed: %s", exc)
        raise HTTPException(status_code=502, detail="Could not authenticate with OneMap")


def _get_token(force_refresh: bool = False) -> str:
    """Return a valid token, logging in again if missing, near expiry, or forced."""
    with _token_lock:
        needs_login = (
            force_refresh
            or _token["value"] is None
            or time.time() > _token["expires_at"] - TOKEN_REFRESH_MARGIN_SECONDS
        )
        if needs_login:
            _login()
        return _token["value"]


def _search_onemap(query: str, token: str) -> dict:
    params = urllib.parse.urlencode(
        {"searchVal": query, "returnGeom": "Y", "getAddrDetails": "Y", "pageNum": 1}
    )
    req = urllib.request.Request(
        f"{ONEMAP_BASE}/api/common/elastic/search?{params}",
        headers={**REQUEST_HEADERS, "Authorization": token},
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read())


@lru_cache(maxsize=512)
def _cached_search(query: str) -> dict:
    """
    Cache results in memory so repeated lookups cost nothing.
    Exceptions are not cached, so a failed lookup is retried next time.
    """
    token = _get_token()
    try:
        return _search_onemap(query, token)
    except urllib.error.HTTPError as exc:
        if exc.code == 401:
            # Token rejected (revoked or expired early): log in again, retry once.
            return _search_onemap(query, _get_token(force_refresh=True))
        raise


@router.get("/geocode")
def geocode(q: str = Query(..., min_length=2, max_length=100)):
    query = " ".join(q.split()).upper()
    try:
        return _cached_search(query)
    except HTTPException:
        raise
    except urllib.error.HTTPError as exc:
        logger.error("OneMap search failed with HTTP %s", exc.code)
        if exc.code == 429:
            raise HTTPException(status_code=429, detail="OneMap rate limit reached, try again shortly")
        raise HTTPException(status_code=502, detail="OneMap search failed")
    except Exception as exc:
        logger.error("OneMap search error: %s", exc)
        raise HTTPException(status_code=502, detail="OneMap search failed")
