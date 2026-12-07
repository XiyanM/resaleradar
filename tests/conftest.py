"""
Shared test setup.

Nothing in this suite talks to AWS, OneMap or data.gov.sg:

- ``boto3.client`` is replaced, before any project module is imported, with a
  factory returning an in-memory ``FakeS3``. Its ``download_fileobj`` serves
  model files from the local ``models/`` folder, so ``backend.model`` loads the
  real geo models offline at import time.
- The ``fake_s3`` fixture swaps the module-level S3 clients in the Lambda and
  market modules for a fresh, empty ``FakeS3`` per test.
"""
import io
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import boto3
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = REPO_ROOT / "models"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
RAW_DIR = REPO_ROOT / "data" / "raw"

# Dummy credentials so nothing can fall through to a real AWS account.
os.environ.update({
    "AWS_ACCESS_KEY_ID": "testing",
    "AWS_SECRET_ACCESS_KEY": "testing",
    "AWS_SESSION_TOKEN": "testing",
    "AWS_DEFAULT_REGION": "ap-southeast-1",
})


class NoSuchKey(Exception):
    pass


class FakeS3:
    """Minimal in-memory stand-in for the boto3 S3 client methods the project uses."""

    exceptions = SimpleNamespace(NoSuchKey=NoSuchKey)

    def __init__(self, model_dir: Path | None = None):
        self.objects: dict[tuple[str, str], bytes] = {}
        self.model_dir = model_dir

    # -- reads -----------------------------------------------------------------
    def get_object(self, Bucket, Key):
        try:
            body = self.objects[(Bucket, Key)]
        except KeyError:
            raise NoSuchKey(Key)
        return {"Body": io.BytesIO(body)}

    def download_fileobj(self, Bucket, Key, Fileobj):
        if (Bucket, Key) in self.objects:
            Fileobj.write(self.objects[(Bucket, Key)])
        elif self.model_dir is not None:
            with open(self.model_dir / Path(Key).name, "rb") as f:
                shutil.copyfileobj(f, Fileobj)
        else:
            raise NoSuchKey(Key)
        Fileobj.flush()

    # -- writes ----------------------------------------------------------------
    def put_object(self, Bucket, Key, Body):
        self.objects[(Bucket, Key)] = Body.encode() if isinstance(Body, str) else Body

    def upload_file(self, Filename, Bucket, Key):
        with open(Filename, "rb") as f:
            self.objects[(Bucket, Key)] = f.read()

    # -- helpers for tests -------------------------------------------------------
    def put_csv(self, bucket: str, key: str, df: pd.DataFrame) -> None:
        self.put_object(bucket, key, df.to_csv(index=False))

    def read_csv(self, bucket: str, key: str) -> pd.DataFrame:
        return pd.read_csv(io.BytesIO(self.objects[(bucket, key)]))

    def keys(self, bucket: str) -> set[str]:
        return {k for (b, k) in self.objects if b == bucket}


def _fake_client(service_name, *args, **kwargs):
    if service_name != "s3":
        raise RuntimeError(f"Tests must not create real boto3 clients (asked for {service_name!r})")
    return FakeS3(model_dir=MODELS_DIR)


# Patch before any project module is imported (they create clients at import time).
boto3.client = _fake_client


@pytest.fixture
def fake_s3(monkeypatch):
    """A fresh in-memory S3, installed into every module that holds a client."""
    import backend.market as market
    import features
    import retrain

    s3 = FakeS3()
    for module in (features, retrain, market):
        monkeypatch.setattr(module, "s3", s3)
    return s3


@pytest.fixture
def predict_request():
    """A realistic /predict body: block 406 Ang Mo Kio Ave 10 (in geocoded_addresses.csv)."""
    return {
        "lat": 1.36200453938712,
        "lon": 103.853879910407,
        "flat_type": "4 ROOM",
        "flat_model": "New Generation",
        "floor_area_sqm": 92.0,
        "storey_midpoint": 8.0,
        "lease_commence_date": 1980,
        "transaction_year": 2026,
        "transaction_month": 3,
    }
