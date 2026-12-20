"""Block profiles: what each HDB block's resale history says about its flats.

Used to pre-fill the predictor form once the user's address is known.
"""
import pandas as pd

BLOCK_KEY = ["block", "street_name"]
REQUIRED_COLUMNS = BLOCK_KEY + ["flat_type", "flat_model", "floor_area_sqm", "lease_commence_date"]


def build_block_profiles(transactions: pd.DataFrame) -> dict[tuple[str, str], dict]:
    """
    Summarise resale transactions per (block, street_name).

    Returns {(block, street_name): profile}, where profile is:
        {
          "lease_commence_date":  most common lease year (ties -> the later year),
          "lease_commence_dates": every lease year seen, ascending,
          "flat_types": {flat_type: [{"flat_model", "floor_area_sqm", "count"}, ...]},
        }
    Each flat type's combinations are sorted by count descending, then by
    flat_model and floor_area_sqm so the order is deterministic.
    Rows missing any required column are ignored. All values are plain
    Python types so a profile can be returned as JSON as-is.
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in transactions.columns]
    if missing:
        raise ValueError(f"transactions is missing columns: {missing}")

    tx = transactions[REQUIRED_COLUMNS].dropna()

    # Lease years per block: count each year, then pick the most common one.
    lease_counts = (
        tx.groupby(BLOCK_KEY + ["lease_commence_date"]).size()
        .rename("count").reset_index()
        .sort_values(BLOCK_KEY + ["count", "lease_commence_date"],
                     ascending=[True, True, False, False])
    )
    lease_all = lease_counts.groupby(BLOCK_KEY)["lease_commence_date"].agg(sorted)
    lease_mode = (
        lease_counts.drop_duplicates(BLOCK_KEY)
        .set_index(BLOCK_KEY)["lease_commence_date"]
        .reindex(lease_all.index)
    )

    profiles = {
        key: {
            "lease_commence_date": int(mode),
            "lease_commence_dates": [int(y) for y in years],
            "flat_types": {},
        }
        for key, mode, years in zip(lease_all.index, lease_mode.to_numpy(), lease_all.to_numpy())
    }

    # (flat_model, floor_area_sqm) combinations per block and flat type.
    combos = (
        tx.groupby(BLOCK_KEY + ["flat_type", "flat_model", "floor_area_sqm"]).size()
        .rename("count").reset_index()
        .sort_values(BLOCK_KEY + ["flat_type", "count", "flat_model", "floor_area_sqm"],
                     ascending=[True, True, True, False, True, True])
    )
    for block, street, flat_type, flat_model, area, count in combos.itertuples(index=False):
        profiles[(block, street)]["flat_types"].setdefault(flat_type, []).append({
            "flat_model": flat_model,
            "floor_area_sqm": float(area),
            "count": int(count),
        })

    return profiles
