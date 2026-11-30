"""
Phase 3B: Entrywise Poisson Anomaly Detection Engine.

Computes entrywise observed counts, expected Poisson counts, prediction
differences, signed Poisson deviance residuals, calibrated anomaly scores,
and configurable severity tiers (Normal, Low Risk, Medium Risk, High Risk,
Critical Risk) at both:
  1. Cross-sectional Store x SKU matrix level
  2. Daily Store x SKU transaction/record level
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from src.config import DEFAULT_RISK_THRESHOLDS
from src.matrix_builder import CrossSectionalMatrices
from src.poisson_model import (
    LowRankPoissonModel,
    compute_exact_poisson_zscore,
    compute_poisson_deviance_residual,
)

SEVERITY_ORDER = ["Normal", "Low Risk", "Medium Risk", "High Risk", "Critical Risk"]


def classify_severity(
    scores: np.ndarray | pd.Series,
    thresholds: Optional[Dict[str, float]] = None,
) -> np.ndarray:
    """
    Map numeric anomaly scores into risk tiers using configurable thresholds.
    """
    thr = thresholds or DEFAULT_RISK_THRESHOLDS
    s = np.asarray(scores, dtype=np.float64)
    return np.select(
        [
            s >= thr["critical"],
            s >= thr["high"],
            s >= thr["medium"],
            s >= thr["low"],
        ],
        [
            "Critical Risk",
            "High Risk",
            "Medium Risk",
            "Low Risk",
        ],
        default="Normal",
    )


class PoissonAnomalyDetector:
    """
    Research-inspired entrywise anomaly detector built on LowRankPoissonModel.
    """

    def __init__(
        self,
        rank: int = 3,
        l2_reg: float = 0.05,
        max_iter: int = 300,
        thresholds: Optional[Dict[str, float]] = None,
        random_state: int = 42,
    ) -> None:
        self.rank = rank
        self.l2_reg = l2_reg
        self.max_iter = max_iter
        self.thresholds = dict(thresholds or DEFAULT_RISK_THRESHOLDS)
        self.random_state = random_state

        self.pos_model = LowRankPoissonModel(
            rank=rank, l2_reg=l2_reg, max_iter=max_iter, random_state=random_state
        )
        self.surplus_model = LowRankPoissonModel(
            rank=max(1, min(2, rank)), l2_reg=l2_reg, max_iter=max_iter, random_state=random_state
        )
        self.obs_days_matrix_: Optional[pd.DataFrame] = None

    def fit(self, matrices: CrossSectionalMatrices) -> "PoissonAnomalyDetector":
        """Fit low-rank Poisson models on Store x SKU positive and surplus matrices."""
        self.pos_model.fit(matrices.count_matrix)
        self.surplus_model.fit(matrices.surplus_matrix)
        self.obs_days_matrix_ = matrices.observation_days.copy()
        return self

    def score_store_sku_matrix(
        self,
        matrices: CrossSectionalMatrices,
        metadata_df: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """
        Compute entrywise Store x SKU matrix anomaly table.
        """
        expected_mat = self.pos_model.predict_expected_matrix()
        obs_mat = matrices.count_matrix.reindex_like(expected_mat).fillna(0.0)
        loss_mat = matrices.loss_matrix.reindex_like(expected_mat).fillna(0.0)
        sales_mat = matrices.sales_matrix.reindex_like(expected_mat).fillna(0.0)
        surplus_mat = matrices.surplus_matrix.reindex_like(expected_mat).fillna(0.0)

        obs_arr = obs_mat.to_numpy()
        exp_arr = expected_mat.to_numpy()

        dev_res = compute_poisson_deviance_residual(obs_arr, exp_arr)
        z_exact = compute_exact_poisson_zscore(obs_arr, exp_arr)
        # Positive-excess cross-sectional anomaly score uses Poisson deviance / exact Z
        anomaly_score = np.maximum(0.0, np.minimum(np.maximum(0.0, dev_res), z_exact + 0.5))
        # Fall back smoothly to positive deviance when z_exact saturates
        anomaly_score = np.where(dev_res > 0, np.maximum(z_exact, dev_res), 0.0)

        severity = classify_severity(anomaly_score, self.thresholds)

        rows = []
        stores = expected_mat.index.tolist()
        products = expected_mat.columns.tolist()
        for i, s_id in enumerate(stores):
            for j, p_id in enumerate(products):
                rows.append(
                    {
                        "store_id": s_id,
                        "product_id": p_id,
                        "observed_count": float(obs_arr[i, j]),
                        "expected_count": round(float(exp_arr[i, j]), 3),
                        "prediction_difference": round(float(obs_arr[i, j] - exp_arr[i, j]), 3),
                        "poisson_deviance_residual": round(float(dev_res[i, j]), 4),
                        "exact_poisson_zscore": round(float(z_exact[i, j]), 4),
                        "anomaly_score": round(float(anomaly_score[i, j]), 4),
                        "anomaly_severity": str(severity[i, j]),
                        "is_anomaly_pred": int(anomaly_score[i, j] >= self.thresholds["medium"]),
                        "estimated_financial_loss": round(float(loss_mat.iloc[i, j]), 2),
                        "surplus_units": float(surplus_mat.iloc[i, j]),
                        "units_sold": float(sales_mat.iloc[i, j]),
                    }
                )

        cell_df = pd.DataFrame(rows)

        if metadata_df is not None:
            store_meta = metadata_df[["store_id", "store_name", "location"]].drop_duplicates("store_id")
            prod_meta = metadata_df[["product_id", "product_name", "category", "unit_cost"]].drop_duplicates("product_id")
            cell_df = cell_df.merge(store_meta, on="store_id", how="left")
            cell_df = cell_df.merge(prod_meta, on="product_id", how="left")

        return cell_df.sort_values("anomaly_score", ascending=False).reset_index(drop=True)

    def score_records(
        self,
        df: pd.DataFrame,
        flag_threshold_key: str = "medium",
    ) -> pd.DataFrame:
        """
        Score individual inventory records using the fitted Store x SKU daily
        expected Poisson rates for both positive shrinkage and surplus overage.
        """
        if self.obs_days_matrix_ is None:
            raise RuntimeError("Detector must be fitted before scoring records.")

        exp_pos_total = self.pos_model.predict_expected_matrix()
        exp_neg_total = self.surplus_model.predict_expected_matrix()
        obs_days = np.maximum(1.0, self.obs_days_matrix_.reindex_like(exp_pos_total).to_numpy())

        daily_pos_rate_mat = pd.DataFrame(
            exp_pos_total.to_numpy() / obs_days,
            index=exp_pos_total.index,
            columns=exp_pos_total.columns,
        )
        daily_neg_rate_mat = pd.DataFrame(
            exp_neg_total.to_numpy() / obs_days,
            index=exp_neg_total.index,
            columns=exp_neg_total.columns,
        )

        # Map Store x SKU daily rates onto each record in vectorized fashion
        pos_lookup = daily_pos_rate_mat.stack()
        neg_lookup = daily_neg_rate_mat.stack()
        pair_index = pd.MultiIndex.from_arrays([df["store_id"], df["product_id"]])

        exp_pos = pair_index.map(pos_lookup).to_numpy(dtype=np.float64)
        exp_neg = pair_index.map(neg_lookup).to_numpy(dtype=np.float64)

        # Replace any unseen store/SKU pair with global daily average
        exp_pos = np.where(np.isnan(exp_pos), float(np.nanmean(daily_pos_rate_mat.to_numpy())), exp_pos)
        exp_neg = np.where(np.isnan(exp_neg), float(np.nanmean(daily_neg_rate_mat.to_numpy())), exp_neg)

        obs_pos = df["positive_discrepancy"].to_numpy(dtype=np.float64)
        obs_neg = df["negative_discrepancy"].to_numpy(dtype=np.float64)

        # Directional Poisson deviance residuals & calibrated exact Poisson Z-scores
        dev_pos = compute_poisson_deviance_residual(obs_pos, exp_pos)
        dev_neg = compute_poisson_deviance_residual(obs_neg, exp_neg)

        z_pos = compute_exact_poisson_zscore(obs_pos, exp_pos)
        z_neg = compute_exact_poisson_zscore(obs_neg, exp_neg)

        # Choose active side (missing vs surplus) per record
        use_neg = (obs_neg > 0) & (z_neg > z_pos)
        observed_count = np.where(use_neg, obs_neg, obs_pos)
        expected_count = np.where(use_neg, exp_neg, exp_pos)
        prediction_diff = np.where(use_neg, obs_neg - exp_neg, obs_pos - exp_pos)
        signed_deviance = np.where(use_neg, -dev_neg, dev_pos)
        anomaly_score = np.maximum(0.0, np.where(use_neg, z_neg, z_pos))

        severity = classify_severity(anomaly_score, self.thresholds)
        cutoff = self.thresholds[flag_threshold_key]

        scored = df.copy()
        scored["observed_count"] = observed_count
        scored["expected_count"] = np.round(expected_count, 4)
        scored["prediction_difference"] = np.round(prediction_diff, 4)
        scored["poisson_deviance_residual"] = np.round(signed_deviance, 4)
        scored["anomaly_score"] = np.round(anomaly_score, 4)
        scored["anomaly_severity"] = severity
        scored["is_anomaly_pred"] = (anomaly_score >= cutoff).astype(int)
        scored["discrepancy_direction"] = np.where(
            obs_pos > 0, "Missing Stock", np.where(obs_neg > 0, "Surplus / Overage", "Balanced")
        )
        return scored
