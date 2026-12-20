"""Lambda orchestration and data.gov.sg download: lambda/refresh_data/lambda_function.py."""
import io
import json
import urllib.error
from email.message import Message

import pytest

import lambda_function as lf


class FakeResponse(io.BytesIO):
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        return None


def _http_error(code):
    return urllib.error.HTTPError("https://x", code, "err", Message(), None)


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    sleeps = []
    monkeypatch.setattr(lf.time, "sleep", lambda s: sleeps.append(s))
    return sleeps


@pytest.fixture
def scripted_urlopen(monkeypatch):
    """Replace urlopen with a script: each item is bytes/dict (response) or an exception."""
    calls = []

    def install(*script):
        queue = list(script)

        def fake_urlopen(req, timeout=None):
            calls.append(req)
            item = queue.pop(0)
            if isinstance(item, Exception):
                raise item
            if isinstance(item, dict):
                item = json.dumps(item).encode()
            return FakeResponse(item)

        monkeypatch.setattr(lf.urllib.request, "urlopen", fake_urlopen)
        return calls

    return install


# ── _api_get ──────────────────────────────────────────────────────────────────

class TestApiGet:
    def test_success(self, scripted_urlopen):
        calls = scripted_urlopen({"ok": 1})
        assert lf._api_get("/v1/x") == {"ok": 1}
        assert calls[0].full_url == "https://api-open.data.gov.sg/v1/x"

    def test_sends_custom_user_agent(self, scripted_urlopen):
        calls = scripted_urlopen({"ok": 1})
        lf._api_get("/v1/x")
        assert not calls[0].get_header("User-agent").startswith("Python-urllib")

    def test_retries_on_429_then_succeeds(self, scripted_urlopen, no_sleep):
        calls = scripted_urlopen(_http_error(429), _http_error(429), {"ok": 1})
        assert lf._api_get("/v1/x", retry_wait_seconds=7) == {"ok": 1}
        assert len(calls) == 3
        assert no_sleep == [7, 7]

    def test_gives_up_after_max_retries(self, scripted_urlopen):
        calls = scripted_urlopen(*[_http_error(429)] * 3)
        with pytest.raises(urllib.error.HTTPError) as exc:
            lf._api_get("/v1/x", max_retries=2)
        assert exc.value.code == 429
        assert len(calls) == 3

    @pytest.mark.parametrize("code", [403, 404, 500])
    def test_other_http_errors_raise_immediately(self, scripted_urlopen, code, no_sleep):
        calls = scripted_urlopen(_http_error(code))
        with pytest.raises(urllib.error.HTTPError):
            lf._api_get("/v1/x")
        assert len(calls) == 1
        assert no_sleep == []


# ── _download_dataset_csv ────────────────────────────────────────────────────

class TestDownloadDatasetCsv:
    def test_polls_until_url_then_downloads(self, scripted_urlopen):
        calls = scripted_urlopen(
            {"code": 0},                                     # initiate
            {"data": {"status": "PENDING"}},                 # poll 1
            {"data": {"status": "DONE", "url": "https://s3/file.csv"}},  # poll 2
            b"a,b\n1,2\n",                                   # CSV
        )
        assert lf._download_dataset_csv("d_abc") == b"a,b\n1,2\n"
        assert "initiate-download" in calls[0].full_url
        assert "poll-download" in calls[1].full_url
        assert calls[3].full_url == "https://s3/file.csv"

    def test_times_out_when_never_ready(self, scripted_urlopen):
        scripted_urlopen({"code": 0}, *[{"data": {"status": "PENDING"}}] * 3)
        with pytest.raises(TimeoutError):
            lf._download_dataset_csv("d_abc", max_polls=3)

    def test_poll_response_without_data_key(self, scripted_urlopen):
        scripted_urlopen({"code": 0}, {}, {"data": {"url": "https://s3/f.csv"}}, b"x")
        assert lf._download_dataset_csv("d_abc") == b"x"


# ── handler ───────────────────────────────────────────────────────────────────

@pytest.fixture
def pipeline(monkeypatch):
    """Stub every external step of the handler and record what ran."""
    state = {"uploads": [], "redeploys": [], "features_ran": False, "retrain_ran": False}
    monkeypatch.setenv("S3_BUCKET", "b")
    monkeypatch.delenv("RENDER_DEPLOY_HOOK_URL", raising=False)

    monkeypatch.setattr(lf, "_download_dataset_csv", lambda ds: b"csv-" + ds.encode())
    monkeypatch.setattr(lf, "_upload_to_s3",
                        lambda data, name, bucket, prefix: state["uploads"].append((bucket, prefix + name)))
    monkeypatch.setattr(lf, "_trigger_render_redeploy", lambda url: state["redeploys"].append(url))

    def features_ok(bucket):
        state["features_ran"] = True
        return {"rows_written": 10}

    def retrain_promoted(bucket):
        state["retrain_ran"] = True
        return {"promoted": True, "reason": "better"}

    monkeypatch.setattr(lf.features, "rebuild_features_with_geo", features_ok)
    monkeypatch.setattr(lf.retrain, "retrain_and_maybe_promote", retrain_promoted)
    return state


def _body(result):
    return json.loads(result["body"])


class TestHandler:
    def test_happy_path_with_promotion_triggers_redeploy(self, pipeline, monkeypatch):
        monkeypatch.setenv("RENDER_DEPLOY_HOOK_URL", "https://hook")
        result = lf.handler({}, None)
        body = _body(result)
        assert result["statusCode"] == 200
        assert pipeline["uploads"] == [("b", "raw-data/hdb_resale_transactions.csv"), ("b", "raw-data/cpi.csv")]
        assert body["transactions"]["status"] == "success"
        assert body["features"] == {"status": "success", "rows_written": 10}
        assert body["retrain"]["promoted"] is True
        assert body["redeploy"] == {"status": "triggered"}
        assert pipeline["redeploys"] == ["https://hook"]

    def test_custom_prefix(self, pipeline, monkeypatch):
        monkeypatch.setenv("S3_PREFIX", "staging/")
        lf.handler({}, None)
        assert pipeline["uploads"][0] == ("b", "staging/hdb_resale_transactions.csv")

    def test_promotion_without_hook_is_skipped(self, pipeline):
        body = _body(lf.handler({}, None))
        assert body["redeploy"]["status"] == "skipped"
        assert pipeline["redeploys"] == []

    def test_no_promotion_means_no_redeploy(self, pipeline, monkeypatch):
        monkeypatch.setenv("RENDER_DEPLOY_HOOK_URL", "https://hook")
        monkeypatch.setattr(lf.retrain, "retrain_and_maybe_promote", lambda b: {"promoted": False})
        body = _body(lf.handler({}, None))
        assert "redeploy" not in body
        assert pipeline["redeploys"] == []

    def test_redeploy_failure_is_recorded_not_raised(self, pipeline, monkeypatch):
        monkeypatch.setenv("RENDER_DEPLOY_HOOK_URL", "https://hook")

        def boom(url):
            raise OSError("render down")

        monkeypatch.setattr(lf, "_trigger_render_redeploy", boom)
        result = lf.handler({}, None)
        assert result["statusCode"] == 200
        assert _body(result)["redeploy"] == {"status": "error", "message": "render down"}

    def test_download_failure_stops_pipeline(self, pipeline, monkeypatch):
        def fail(ds):
            if ds == lf.CPI_DATASET_ID:
                raise TimeoutError("not ready")
            return b"csv"

        monkeypatch.setattr(lf, "_download_dataset_csv", fail)
        result = lf.handler({}, None)
        body = _body(result)
        assert result["statusCode"] == 500
        assert body["transactions"]["status"] == "success"
        assert body["cpi"] == {"status": "error", "message": "not ready"}
        assert not pipeline["features_ran"]
        assert not pipeline["retrain_ran"]

    def test_first_download_failure_skips_second(self, pipeline, monkeypatch):
        attempted = []

        def fail(ds):
            attempted.append(ds)
            raise OSError("network")

        monkeypatch.setattr(lf, "_download_dataset_csv", fail)
        result = lf.handler({}, None)
        assert result["statusCode"] == 500
        assert attempted == [lf.TRANSACTIONS_DATASET_ID]
        assert pipeline["uploads"] == []

    def test_feature_failure_stops_before_retrain(self, pipeline, monkeypatch):
        def fail(bucket):
            raise KeyError("latitude")

        monkeypatch.setattr(lf.features, "rebuild_features_with_geo", fail)
        result = lf.handler({}, None)
        assert result["statusCode"] == 500
        assert _body(result)["features"]["status"] == "error"
        assert not pipeline["retrain_ran"]

    def test_retrain_failure_returns_200_with_error(self, pipeline, monkeypatch):
        def fail(bucket):
            raise ValueError("bad data")

        monkeypatch.setattr(lf.retrain, "retrain_and_maybe_promote", fail)
        result = lf.handler({}, None)
        assert result["statusCode"] == 200
        assert _body(result)["retrain"] == {"status": "error", "message": "bad data"}

    def test_missing_bucket_env_raises(self, pipeline, monkeypatch):
        monkeypatch.delenv("S3_BUCKET")
        with pytest.raises(KeyError):
            lf.handler({}, None)


def test_trigger_render_redeploy_posts(scripted_urlopen):
    calls = scripted_urlopen(b"")
    lf._trigger_render_redeploy("https://api.render.com/deploy/x")
    assert calls[0].get_method() == "POST"
    assert calls[0].full_url == "https://api.render.com/deploy/x"


def test_upload_to_s3_uses_prefix(fake_s3, monkeypatch):
    monkeypatch.setattr(lf.boto3, "client", lambda name: fake_s3)
    lf._upload_to_s3(b"data", "cpi.csv", "b", "raw-data/")
    assert fake_s3.get_object("b", "raw-data/cpi.csv")["Body"].read() == b"data"
