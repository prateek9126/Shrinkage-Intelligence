"""
Phase 4A: Comparative Baseline Models (Isolation Forest & Rule-Based Detector).

Provides two comparative baselines against the Low-Rank Poisson Anomaly Detector:
1. RuleBasedDetector: Static threshold heuristics commonly used in legacy ERP
   inventory exception reports (fixed unit discrepancy or shrinkage % cutoffs).
2. IsolationForestBaseline: Unsupervised tree-based anomaly detection using
   scikit-learn's IsolationForest on scaled operational features.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from src.config import ISOLATION_FOREST_CONFIG

BASELINE_FEATURE_COLS: List[str] = [
    "positive_discrepancy",
    "negative_discrepancy",
    "shrinkage_pct",
    "units_sold",
    "stock_adjustment",
    "damaged_quantity",
    "returned_quantity",
    "days_to_expiry",
    "unadjusted_damage_gap",
    "adjustment_ratio",
    "demand_zscore",
    "unit_cost",
]


class RuleBasedDetector:
    """
    Simple fixed-threshold ERP rule baseline.
    Flags a record if absolute discrepancy >= min_abs_units OR shrinkage_pct >= min_shrinkage_pct.
    """

    def __init__(
        self,
        min_abs_units: int = 4,
        min_shrinkage_pct: float = 6.0,
    ) -> None:
        self.min_abs_units = min_abs_units
        self.min_shrinkage_pct = min_shrinkage_pct

    def score_records(self, df: pd.DataFrame) -> pd.DataFrame:
        abs_disc = df["abs_discrepancy"].to_numpy(dtype=np.float64)
        shrink_pct = df["shrinkage_pct"].to_numpy(dtype=np.float64)

        pred = ((abs_disc >= self.min_abs_units) | (shrink_pct >= self.min_shrinkage_pct)).astype(int)
        # Continuous heuristic score for ranking / ROC-AUC comparison
        score = np.maximum(abs_disc / max(1, self.min_abs_units), shrink_pct / max(0.1, self.min_shrinkage_pct))

        out = pd.DataFrame(
            {
                "transaction_id": df["transaction_id"],
                "rule_score": np.round(score, 4),
                "rule_pred": pred,
            },
            index=df.index,
        )
        return out


class IsolationForestBaseline:
    """
    Unsupervised Isolation Forest baseline operating on tabular operational
    inventory features (without cross-sectional Store x SKU matrix structure).
    """

    def __init__(
        self,
        n_estimators: int = ISOLATION_FOREST_CONFIG["n_estimators"],
        contamination: float = ISOLATION_FOREST_CONFIG["contamination"],
        random_state: int = ISOLATION_FOREST_CONFIG["random_state"],
        feature_cols: Optional[List[str]] = None,
    ) -> None:
        self.n_estimators = n_estimators
        self.contamination = contamination
        self.random_state = random_state
        self.feature_cols = feature_cols or list(BASELINE_FEATURE_COLS)

        self.scaler = StandardScaler()
        self.model = IsolationForest(
            n_estimators=self.n_estimators,
            contamination=self.contamination,
            random_state=self.random_state,
            n_jobs=-1,
        )
        self.is_fitted_: bool = False

    def fit(self, df: pd.DataFrame) -> "IsolationForestBaseline":
        X = df[self.feature_cols].to_numpy(dtype=np.float64)
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled)
        self.is_fitted_ = True
        return self

    def score_records(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.is_fitted_:
            raise RuntimeError("IsolationForestBaseline must be fitted before scoring.")
        X = df[self.feature_cols].to_numpy(dtype=np.float64)
        X_scaled = self.scaler.transform(X)

        raw_pred = self.model.predict(X_scaled)  # -1 = anomaly, 1 = normal
        pred_binary = (raw_pred == -1).astype(int)
        # Negate decision_function so higher score = more anomalous
        anom_score = -self.model.decision_function(X_scaled)

        return pd.DataFrame(
            {
                "transaction_id": df["transaction_id"],
                "iforest_score": np.round(anom_score, 4),
                "iforest_pred": pred_binary,
            },
            index=df.index,
        )
