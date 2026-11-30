"""
Phase 2B: Inventory Calculations and Feature Engineering.

Computes discrepancy metrics, financial loss vs. separate negative overage
tracking, operational shrinkage signals (expiry proximity, unadjusted damage,
paired category mislabeling signals, abnormal stock adjustments, and demand
surge z-scores), and time-window features.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def engineer_inventory_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute inventory accounting discrepancies, financial losses, and
    operational risk features from a validated inventory dataframe.
    """
    feat = df.copy()

    # Core inventory discrepancy calculations
    feat["inventory_discrepancy"] = (
        feat["expected_closing_stock"] - feat["physical_closing_stock"]
    )
    feat["positive_discrepancy"] = np.maximum(0, feat["inventory_discrepancy"])
    feat["negative_discrepancy"] = np.maximum(0, -feat["inventory_discrepancy"])
    feat["abs_discrepancy"] = np.abs(feat["inventory_discrepancy"])

    # Financial calculations (negative discrepancies tracked separately as surplus)
    feat["estimated_financial_loss"] = np.round(
        feat["positive_discrepancy"] * feat["unit_cost"], 2
    )
    feat["surplus_value"] = np.round(
        feat["negative_discrepancy"] * feat["unit_cost"], 2
    )
    feat["inventory_value"] = np.round(
        feat["physical_closing_stock"] * feat["unit_cost"], 2
    )
    feat["expected_inventory_value"] = np.round(
        feat["expected_closing_stock"] * feat["unit_cost"], 2
    )
    feat["sales_revenue"] = np.round(feat["units_sold"] * feat["selling_price"], 2)

    # Stock flow exposure & shrinkage percentage
    feat["total_available_units"] = np.maximum(
        1, feat["opening_stock"] + feat["stock_received"]
    )
    feat["shrinkage_pct"] = np.round(
        (feat["positive_discrepancy"] / feat["total_available_units"]) * 100.0, 4
    )
    feat["turnover_rate"] = np.round(
        feat["units_sold"] / feat["total_available_units"], 4
    )

    # Expiry & spoilage operational signals
    feat["days_to_expiry"] = (feat["expiry_date"] - feat["date"]).dt.days
    feat["is_near_expiry"] = (feat["days_to_expiry"] <= 2).astype(int)
    feat["is_expired"] = (feat["days_to_expiry"] < 0).astype(int)
    feat["unadjusted_damage_gap"] = np.maximum(
        0, feat["damaged_quantity"] - np.maximum(0, feat["stock_adjustment"])
    )
    feat["adjustment_ratio"] = np.round(
        np.abs(feat["stock_adjustment"]) / feat["total_available_units"], 4
    )
    feat["negative_adjustment_flag"] = (feat["stock_adjustment"] < 0).astype(int)

    # Temporal features
    feat["year_month"] = feat["date"].dt.to_period("M").astype(str)
    feat["year_week"] = feat["date"].dt.strftime("%Y-W%W")
    feat["day_of_week"] = feat["date"].dt.day_name()
    feat["is_weekend"] = (feat["date"].dt.dayofweek >= 4).astype(int)

    # Rolling Store-SKU demand baseline to distinguish sudden demand spikes from shrinkage
    feat = feat.sort_values(["store_id", "product_id", "date"]).reset_index(drop=True)
    grp = feat.groupby(["store_id", "product_id"], sort=False)

    rolling_sold_mean = grp["units_sold"].transform(
        lambda s: s.rolling(window=14, min_periods=3).mean().shift(1)
    )
    rolling_sold_std = grp["units_sold"].transform(
        lambda s: s.rolling(window=14, min_periods=3).std().shift(1)
    )
    global_sku_mean = feat.groupby("product_id")["units_sold"].transform("mean")
    rolling_sold_mean = rolling_sold_mean.fillna(global_sku_mean)
    rolling_sold_std = rolling_sold_std.fillna(np.maximum(1.0, np.sqrt(rolling_sold_mean)))

    feat["demand_zscore"] = np.round(
        (feat["units_sold"] - rolling_sold_mean) / np.maximum(1.0, rolling_sold_std), 3
    )

    # Mislabeling operational signal: check if same store + category + date has an opposite-sign discrepancy
    cat_day = feat.groupby(["store_id", "category", "date"], sort=False)
    feat["cat_day_max_pos"] = cat_day["positive_discrepancy"].transform("max")
    feat["cat_day_max_neg"] = cat_day["negative_discrepancy"].transform("max")
    feat["paired_opposite_discrepancy_flag"] = (
        (feat["abs_discrepancy"] >= 3)
        & (feat["cat_day_max_pos"] >= 3)
        & (feat["cat_day_max_neg"] >= 3)
    ).astype(int)

    return feat
