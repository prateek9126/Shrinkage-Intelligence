"""
Phase 2C: Cross-Sectional Store x SKU Matrix Builder.

Constructs aligned cross-sectional matrices (Rows = Retail Stores,
Columns = Product SKUs) over a consistent observation period for
low-rank Poisson matrix modelling and shrinkage diagnostics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd


@dataclass
class CrossSectionalMatrices:
    """Container for aligned Store x SKU matrices over a shared observation window."""

    count_matrix: pd.DataFrame          # Positive inventory discrepancy counts
    surplus_matrix: pd.DataFrame        # Negative discrepancy (overage) counts
    loss_matrix: pd.DataFrame           # Estimated financial loss ($)
    exposure_matrix: pd.DataFrame       # Total available units handled
    sales_matrix: pd.DataFrame          # Total units sold
    observation_days: pd.DataFrame      # Number of days observed per cell
    gt_anomaly_days: Optional[pd.DataFrame] = None  # Synthetic ground-truth anomaly count (eval only)
    start_date: str = ""
    end_date: str = ""


def build_store_sku_matrices(
    df: pd.DataFrame,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    value_col: str = "positive_discrepancy",
) -> CrossSectionalMatrices:
    """
    Aggregate inventory records into aligned Store x SKU cross-sectional matrices
    over a consistent observation period.

    Parameters
    ----------
    df : pd.DataFrame
        Feature-engineered inventory dataframe.
    start_date, end_date : str | None
        Optional inclusive ISO date bounds to ensure a uniform observation period.
    value_col : str
        Column to aggregate into `count_matrix` (default: 'positive_discrepancy').
    """
    work = df.copy()
    work["date"] = pd.to_datetime(work["date"])

    if start_date is not None:
        work = work[work["date"] >= pd.to_datetime(start_date)]
    if end_date is not None:
        work = work[work["date"] <= pd.to_datetime(end_date)]

    if work.empty:
        raise ValueError("No inventory records remain in the selected observation window.")

    stores = sorted(work["store_id"].unique().tolist())
    products = sorted(work["product_id"].unique().tolist())

    def _pivot(col: str, aggfunc: str = "sum") -> pd.DataFrame:
        piv = work.pivot_table(
            index="store_id",
            columns="product_id",
            values=col,
            aggfunc=aggfunc,
            fill_value=0,
        )
        return piv.reindex(index=stores, columns=products, fill_value=0)

    count_matrix = _pivot(value_col, "sum").astype(float)
    surplus_matrix = _pivot("negative_discrepancy", "sum").astype(float)
    loss_matrix = _pivot("estimated_financial_loss", "sum").astype(float)
    exposure_matrix = _pivot("total_available_units", "sum").astype(float)
    sales_matrix = _pivot("units_sold", "sum").astype(float)
    observation_days = _pivot("transaction_id", "count").astype(int)

    gt_matrix = None
    if "is_anomaly_gt" in work.columns:
        gt_matrix = _pivot("is_anomaly_gt", "sum").astype(int)

    # Verify nonnegativity of count matrix for Poisson modelling
    if (count_matrix.to_numpy() < 0).any():
        raise ValueError(f"Count matrix ({value_col}) contains negative entries.")

    return CrossSectionalMatrices(
        count_matrix=count_matrix,
        surplus_matrix=surplus_matrix,
        loss_matrix=loss_matrix,
        exposure_matrix=exposure_matrix,
        sales_matrix=sales_matrix,
        observation_days=observation_days,
        gt_anomaly_days=gt_matrix,
        start_date=work["date"].min().strftime("%Y-%m-%d"),
        end_date=work["date"].max().strftime("%Y-%m-%d"),
    )
