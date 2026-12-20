# Plan: Block-based auto-fill for the predictor form

## Problem

Users drop off at data entry. Few people know their flat model or lease commencement year, and many don't know their exact floor area.

## Idea

The training data already records, for every block, which flat types, flat models, floor areas and lease years exist. After the user enters an address, look up that block's history and pre-fill or narrow the form. The model and its accuracy don't change. Only the way inputs are collected changes.

## Decisions (made 20 Dec 2026)

- Floor plan upload is out of scope: users rarely have one to hand, the flat model isn't usually printed on it, and the block lookup covers the same need.
- "Not sure" option: when a block has several flat model/area combinations for the chosen flat type, the user can pick "Not sure". The site runs `/predict` once per combination and shows the spread: headline range = min to max of the q50 predictions; interval = min q10 to max q90. SHAP, sliders and the map use the most common combination.
- Block profiles are computed by the backend at startup, from the same `geocoded_addresses.csv` + `hdb_resale_transactions.csv` join that `backend/model.py` already does for the block→town lookup. No Lambda, S3 or IAM change is needed. Freshness matches the town lookup's: the profiles are only as current as the transactions file the backend loads. (Originally planned as a Lambda-generated `models/block_profiles.json`; dropped 20 Dec 2026 once the existing CLAUDE.md showed the backend already holds this data.)
- Address matching uses coordinates, not names: OneMap returns full street names ("YUAN CHING ROAD") while HDB data uses abbreviations ("YUAN CHING RD"). Each profile stores its block's lat/lon from `geocoded_addresses.csv`; the backend picks the nearest profile within ~50 m of the geocoded point. Reuse the existing nearest-block logic used for town inference if it fits.
- If no profile matches (a new block with no resale history), fall back to the current manual form.
- AWS: the account is on the Paid plan. Claude Code asks before every `aws` command; destructive commands are denied in `.claude/settings.json`.
- Workflow: Claude explains new functions and proposes commit messages; Xiyan commits.

## Steps

Each step ends with a test and a proposed commit. Stop after each step for review.

### 0. Verify the data supports the idea (no code changes)
First, find out where the backend's `data/raw/hdb_resale_transactions.csv` comes from on Render (committed snapshot? which month is its latest row?). Report this, because it sets how fresh the profiles are.
Then run against that CSV:
- how many blocks have more than one `lease_commence_date` (expected: very few);
- distribution of distinct (flat_model, floor_area_sqm) combinations per (block, street_name, flat_type) — median, 90th percentile, max;
- how many transaction addresses fail to match `geocoded_addresses.csv`.
Report the numbers before continuing. If combinations per block and type are often more than ~5, revisit the "Not sure" design (consider rounding area or grouping models).

### 1. Profile builder (pure function, with tests)
Add `build_block_profiles(transactions_df, geocoded_df) -> dict` to the backend (e.g. `backend/blocks.py`). Build it once at import time, from the DataFrames `model.py` already loads; don't read the CSVs a second time. Suggested output shape, keyed by HDB address:
```json
{
  "138B YUAN CHING RD": {
    "lat": 1.3284, "lon": 103.7243,
    "lease_commence_date": 2013,
    "flat_types": {
      "4 ROOM": [{"flat_model": "Model A", "floor_area_sqm": 92.0, "count": 41}]
    }
  }
}
```
Sort combinations by count, descending. If a block has several lease years, keep the most common, but record all of them. Unit-test it on a small hand-made DataFrame (offline, consistent with `tests/conftest.py`). Check a known block (138B Yuan Ching Rd) by hand, and check that startup time and memory on Render's free tier stay reasonable.
Commit: `feat: add block profile builder`

### 2. Backend endpoint
Expose `GET /block-profile?lat=&lon=`, returning the profile or a 404 with a clear message when nothing is within ~50 m. Add a test.
Commit: `feat: add block profile lookup endpoint`

### 3. Frontend
- Address first. After `/geocode`, call `/block-profile`.
- Auto-fill and lock lease commencement (with an "edit" link in case of errors).
- Flat type dropdown limited to the types in the profile.
- Model/area choices shown as one list ("Model A · 92 sqm"), plus "Not sure" when there's more than one.
- Storey range and transaction month as today.
- "Not sure" → parallel `/predict` calls (`Promise.all`), spread display as decided above.
- No profile → current manual form.
Commit(s): `feat: prefill flat details from block history`, then `feat: show price spread when flat model is unknown` if done separately.

### 4. Deploy and verify
Push. Confirm the backend deploy builds the profiles, and test on the live site with: a known block, a block with several combinations, and an address outside the dataset.

### 5. Docs
Update the README and the project roadmap. Note the reversal of "geocoding stays client-side" (now proxied by `/geocode` because OneMap requires tokens) and add this feature.
Commit: `docs: document block auto-fill and geocoding proxy`
