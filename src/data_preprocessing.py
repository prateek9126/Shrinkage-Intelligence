"""
Phase 2A: Data Validation and Cleaning Pipeline.

Validates raw inventory CSV or database records, coerces data types,
verifies inventory accounting identities, and prepares clean records
for feature engineering and matrix construction.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from src.config import DEFAULT_DATASET_PATH

REQUIRED_COLUMNS = [
    "transaction_id",
    "date",
    "store_id",
    "store_name",
    "product_id",
    "product_name",
    "category",
    "opening_stock",
    "stock_received",
    "units_sold",
    "expected_closing_stock",
    "physical_closing_stock",
    "stock_adjustment",
    "unit_cost",
    "selling_price",
    "supplier_id",
    "shift_id",
    "shift_name",
    "expiry_date",
    "damaged_quantity",
    "returned_quantity",
    "location",
]

NUMERIC_INT_COLS = [
    "opening_stock",
    "stock_received",
    "units_sold",
    "expected_closing_stock",
    "physical_closing_stock",
    "stock_adjustment",
    "damaged_quantity",
    "returned_quantity",
]

NUMERIC_FLOAT_COLS = ["unit_cost", "selling_price"]


def load_inventory_data(path: Path | str = DEFAULT_DATASET_PATH) -> pd.DataFrame:
    """Load raw inventory CSV from disk."""
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Inventory dataset not found at: {csv_path}")
    return pd.read_csv(csv_path)


def validate_and_clean_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """
    Validate schema, clean anomalies/nulls in raw fields, enforce types,
    and verify accounting identities.

    Returns
    -------
    cleaned_df : pd.DataFrame
        Validated and cleaned inventory dataframe.
    report : dict
        Summary of validation checks and cleaning actions.
    """
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    cleaned = df.copy()
    initial_rows = len(cleaned)

    # Deduplicate by transaction_id if needed
    cleaned = cleaned.drop_duplicates(subset=["transaction_id"]).reset_index(drop=True)
    duplicates_removed = initial_rows - len(cleaned)

    # Parse dates
    cleaned["date"] = pd.to_datetime(cleaned["date"], errors="coerce")
    cleaned["expiry_date"] = pd.to_datetime(cleaned["expiry_date"], errors="coerce")

    invalid_dates = int(cleaned["date"].isna().sum() + cleaned["expiry_date"].isna().sum())
    if invalid_dates > 0:
        cleaned = cleaned.dropna(subset=["date", "expiry_date"]).reset_index(drop=True)

    # Coerce numeric columns
    for col in NUMERIC_INT_COLS:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce").fillna(0).astype(int)

    for col in NUMERIC_FLOAT_COLS:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce").fillna(0.0).astype(float)

    # Enforce nonnegative physical quantities where required by business logic
    for col in ["opening_stock", "stock_received", "units_sold", "physical_closing_stock", "damaged_quantity", "returned_quantity"]:
        cleaned[col] = np.maximum(0, cleaned[col])

    # Recompute expected_closing_stock cleanly according to accounting formula:
    # Expected Closing Stock = Opening Stock + Stock Received - Units Sold - Recorded Adjustments
    recomputed_expected = (
        cleaned["opening_stock"]
        + cleaned["stock_received"]
        - cleaned["units_sold"]
        - cleaned["stock_adjustment"]
    )
    accounting_mismatches = int((cleaned["expected_closing_stock"] != recomputed_expected).sum())
    cleaned["expected_closing_stock"] = recomputed_expected

    # Clean string fields
    str_cols = ["store_id", "store_name", "product_id", "product_name", "category", "supplier_id", "shift_id", "shift_name", "location"]
    for col in str_cols:
        cleaned[col] = cleaned[col].astype(str).str.strip()

    cleaned = cleaned.sort_values(["date", "store_id", "product_id"]).reset_index(drop=True)

    report = {
        "initial_rows": initial_rows,
        "final_rows": len(cleaned),
        "duplicates_removed": duplicates_removed,
        "invalid_dates_dropped": invalid_dates,
        "accounting_mismatches_fixed": accounting_mismatches,
        "date_range": (
            cleaned["date"].min().strftime("%Y-%m-%d"),
            cleaned["date"].max().strftime("%Y-%m-%d"),
        ),
    }
    return cleaned, report
