"""
Unit tests for Phase 1 & Phase 2: Dataset generation, validation, and feature engineering.
"""

from __future__ import annotations

import numpy as np

from src.data_generation import generate_retail_inventory_dataset, validate_generated_dataset
from src.data_preprocessing import validate_and_clean_data
from src.feature_engineering import engineer_inventory_features
from src.matrix_builder import build_store_sku_matrices


def test_generate_and_validate_small_window():
    df = generate_retail_inventory_dataset(num_days=14, seed=123, output_path=None)
    summary = validate_generated_dataset(df)

    assert summary["stores"] == 12
    assert summary["products"] == 100
    assert summary["categories"] == 10
    assert summary["rows"] == 12 * 100 * 14
    assert summary["total_positive_discrepancy_units"] >= 0
    assert summary["total_negative_discrepancy_units"] >= 0


def test_accounting_and_separate_surplus_features():
    df = generate_retail_inventory_dataset(num_days=14, seed=99, output_path=None)
    clean, _ = validate_and_clean_data(df)
    feat = engineer_inventory_features(clean)

    # Expected Closing Stock = Opening + Received - Sold - Stock Adjustment
    expected = feat["opening_stock"] + feat["stock_received"] - feat["units_sold"] - feat["stock_adjustment"]
    assert (feat["expected_closing_stock"] == expected).all()

    # Negative discrepancies must not produce positive financial loss
    neg_rows = feat[feat["inventory_discrepancy"] < 0]
    if not neg_rows.empty:
        assert (neg_rows["estimated_financial_loss"] == 0.0).all()
        assert (neg_rows["surplus_value"] > 0.0).all()

    mats = build_store_sku_matrices(feat)
    assert mats.count_matrix.shape == (12, 100)
    assert np.all(mats.count_matrix.to_numpy() >= 0)
