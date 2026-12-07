# CLAUDE.md

ResaleRadar predicts HDB resale prices in Singapore. It has three parts:
- **Backend** (`backend/`): a FastAPI app hosted on Render as a Web Service.
- **Frontend** (`frontend/`): vanilla HTML/CSS/JS with Plotly and Leaflet, hosted on Render as a Static Site.
- **Retraining pipeline** (`lambda/refresh_data/`): an AWS Lambda container that EventBridge triggers monthly. It downloads fresh data and rebuilds the features. Then it retrains four XGBoost models and promotes them only if they beat the live model (champion/challenger). See README.md for the user-facing overview.

## Commands

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt          # deps live at repo root (README's backend/requirements.txt is wrong)

uvicorn backend.main:app --reload        # run from repo root: imports are `backend.*`
cd frontend && python -m http.server 3000
```

- **The backend needs AWS credentials.** It reads S3 bucket `resaleradar` (ap-southeast-1) at import time, and startup fails without access. `/geocode` also needs `ONEMAP_EMAIL` and `ONEMAP_PASSWORD`, kept in `.env`, which must never be committed. Optional settings are `S3_BUCKET` and `MODEL_PREFIX` (default `models/`).
- **Local end-to-end needs two temporary edits.** `API_BASE` in [frontend/app.js:3](frontend/app.js#L3) is hard-coded to the production backend. CORS in [backend/main.py](backend/main.py) only allows `https://resaleradar-frontend.onrender.com`. Change both for local testing, and don't commit those edits.
- **Lambda smoke scripts** run from inside `lambda/refresh_data/` and use real AWS:
  - `test_local.py`: download from data.gov.sg only. It doesn't touch S3.
  - `test_local_features.py`: **overwrites the live `processed-data/features_with_geo.csv` in S3.**
  - `test_local_retrain.py`: trains and writes to `models-test/`, so it is safe for the live models.
- **Tests:** `venv/bin/python -m pytest`. Skip the slow test with `-m "not slow"`. Use `python -m pytest` because the venv's `pytest` launcher points at an old path.
  - **Fully offline.** [tests/conftest.py](tests/conftest.py) replaces `boto3.client` with an in-memory `FakeS3` before any project import. The backend then loads the real models from the local `models/` folder. OneMap, data.gov.sg and Render are faked inside the tests themselves.
  - **[tests/test_parity.py](tests/test_parity.py)** pins serving and training together. Known mismatches are `xfail(strict=True)`: once one is fixed its test XPASSes and fails, so remove the marker.
  - **The slow test** trains on a sample of `data/processed/features_with_geo.csv`, which is gitignored. It skips when the file is missing.
  - **The old manual scripts** are now in `scripts/manual/` and are stale.
  - **There is no CI yet.**

## Architecture

### Backend
- **Endpoints:**
  - `GET /health`
  - `GET /market-data` ([backend/market.py](backend/market.py))
  - `POST /predict` ([backend/model.py](backend/model.py))
  - `GET /geocode` ([backend/geocode.py](backend/geocode.py)): a OneMap proxy. It caches the auth token, re-logs in once on a 401, and keeps an `lru_cache` of results.
- **`backend/model.py` does all its loading at import time:**
  - 4 boosters from S3: `xgb_geo_baseline.json` and `xgb_geo_q10/q50/q90.json`.
  - The amenity CSVs from `data/processed/`.
  - A block→town lookup that joins `data/processed/geocoded_addresses.csv` with `data/raw/hdb_resale_transactions.csv`.
  - The local `models/*.json` files are dev reference copies. Serving never reads them.
- **Predict flow:**
  1. Haversine geo features. MRT stations are filtered by `opening_date`; hawker centres by status or `completion_year`.
  2. Town inferred from the nearest geocoded block.
  3. One-hot encode `town` and `flat_model`.
  4. Predict q10/q50/q90. Each prediction is isotonic-corrected over a 1–99 remaining-lease grid (`_monotonic_lease_predict`) and then sorted into lower/mid/upper.
  5. SHAP values come from the **baseline** model only.
  6. `feature_overrides` power the frontend's what-if sliders.
- **Prices are real 2024 dollars** (CPI-deflated). `/market-data` returns `base_cpi` (the 2024 average) and `current_cpi`, and the frontend converts to current dollars. `get_market_data()` is cached with `lru_cache` for the life of the process, so its data refreshes only on a restart or redeploy.

### Retraining Lambda (`lambda_function.handler`)
1. It downloads the HDB transactions and CPI datasets from data.gov.sg (initiate/poll download API) into S3 `raw-data/`.
2. `features.rebuild_features_with_geo` reads `raw-data/` and `reference-data/` (the static amenity data) and writes `processed-data/features_with_geo.csv`. The work is chunked and vectorised (`BATCH_SIZE`) to fit Lambda memory.
3. `retrain.retrain_and_maybe_promote` trains the baseline and the q10/q50/q90 models with `random_state=44` and a 60/20/20 split. It promotes only if the q50 test MAPE is below the value in `models/metrics.json`. On promotion it overwrites `models/` and POSTs `RENDER_DEPLOY_HOOK_URL`, and Render's restart is how the backend picks up the new models.
4. The container is built from `lambda/refresh_data/Dockerfile` and has its own `requirements.txt`. That file copies only `lambda_function.py`, `features.py` and `retrain.py`. The IAM policies are in `aws/iam/`.

### S3 layout (bucket `resaleradar`)
| Prefix | Contents |
|---|---|
| `raw-data/` | `hdb_resale_transactions.csv`, `cpi.csv` (refreshed monthly; also read by `/market-data`) |
| `reference-data/` | static amenity datasets used by the Lambda |
| `processed-data/` | `features_with_geo.csv` |
| `models/` | live models + `metrics.json` (champion) |
| `models-test/` | scratch output of `test_local_retrain.py` |

### Other directories
- **`scripts/train.py` and `scripts/launch_training_job.py`:** a SageMaker script-mode path. It's unused because the account's SageMaker quota is blocked.
- **`notebooks/01–07`:** the original EDA and feature work that the Lambda code was ported from. The file name `notebooks/ 01_exploration.ipynb` has a leading space.
- **`src/`:** empty, untracked folders. Ignore it.

## Training/serving parity: the main thing to get right

Feature logic is **duplicated** in three places:
- `backend/model.py` (serving)
- `lambda/refresh_data/features.py` and `retrain.py` (live training)
- `scripts/train.py` (unused)

There is no shared module. A change on one side must be mirrored on the other:
- **Feature order.** `FEATURE_NAMES` in `backend/model.py` must match the training column order. Training builds dummies with `pd.get_dummies`, so the town and flat-model columns come out alphabetical. `TOWNS` and `FLAT_MODELS` in [backend/schemas.py](backend/schemas.py) must list exactly the categories present in the training data, in that order. A new town or flat model in fresh data changes the feature count.
- **Constants that must match:**
  - `MATURE_ESTATES`
  - `FLAT_TYPE_MAP` (serving) ↔ `FLAT_TYPE_ORDER` (training)
  - the CBD coordinates
  - the distance thresholds (500m, 1km, 2km, 300m)
  - the MRT and hawker temporal filters
  - the 2024 base-CPI year (`features._apply_cpi_adjustment` ↔ `market._compute_base_cpi`)
- **Known mismatches** (each is an xfail in `tests/test_parity.py`):
  - `CBD_LON` is `103.8511` in serving but `103.8513` in the Lambda.
  - Serving counts only `PRIMARY` as a primary school. Training also counts `MIXED LEVEL (P1-S4)`.
  - Serving includes any hawker whose status starts with "Existing", whatever its `completion_year`. Training includes only those with `completion_year` ≤ the transaction year, or with no year.
  - Count radii use `<=` in serving and `<` in training.
- **Lease monotonicity** is enforced twice. The training side uses `monotone_constraints` on `remaining_lease_years`. The serving side uses the isotonic correction, which is the real guarantee because XGBoost doesn't fully enforce monotone constraints under quantile loss.

## Conventions
- **Commits** are one line in `type: description` form (`feat:`, `fix:`, `docs:`). Do not add a Co-Authored-By or Claude attribution trailer.
- **Outbound HTTP** uses `urllib` with an explicit `User-Agent`. data.gov.sg's Cloudflare blocks the default `Python-urllib` UA.
- **Lambda modules** read env vars (`S3_BUCKET`, `S3_PREFIX`, `RENDER_DEPLOY_HOOK_URL`) inside `handler`, not at module scope, so they can be imported locally without credentials. Keep it that way.
- **Errors:** backend endpoints wrap failures in `HTTPException`. `/predict` and `/market-data` return 500 with the exception message.
