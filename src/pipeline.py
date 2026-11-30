"""
End-to-End Modular Analytics Pipeline — Project TX-MGT-01.

Orchestrates:
  CSV / PostgreSQL -> Data Validation & Cleaning -> Feature Engineering ->
  Store x SKU Matrix -> Low-Rank Poisson Model -> Entrywise Anomaly Detection ->
  Baseline Comparison -> Loss Attribution -> Persistence -> Reports & Recommendations.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, Optional

import pandas as pd

from src.anomaly_detection import PoissonAnomalyDetector
from src.baseline_model import IsolationForestBaseline, RuleBasedDetector
from src.config import (
    DEFAULT_DATASET_PATH,
    DEFAULT_RISK_THRESHOLDS,
    ISOLATION_FOREST_CONFIG,
    MODELS_DIR,
    POISSON_MODEL_CONFIG,
    REPORTS_DIR,
)
from src.data_generation import generate_retail_inventory_dataset
from src.data_preprocessing import load_inventory_data, validate_and_clean_data
from src.database import DatabaseManager
from src.evaluation import run_comparative_evaluation
from src.feature_engineering import engineer_inventory_features
from src.loss_attribution import run_full_attribution
from src.matrix_builder import build_store_sku_matrices
from src.recommendations import generate_recommendations


def run_full_pipeline(
    csv_path: Path | str = DEFAULT_DATASET_PATH,
    thresholds: Optional[Dict[str, float]] = None,
    rank: int = POISSON_MODEL_CONFIG["rank"],
    l2_reg: float = POISSON_MODEL_CONFIG["l2_reg"],
    contamination: float = ISOLATION_FOREST_CONFIG["contamination"],
    persist_db: bool = False,
    save_artifacts: bool = True,
) -> Dict[str, object]:
    """
    Execute the complete shrinkage detection & loss attribution pipeline.
    """
    thr = dict(thresholds or DEFAULT_RISK_THRESHOLDS)
    csv_file = Path(csv_path)
    if not csv_file.exists():
        generate_retail_inventory_dataset(output_path=csv_file)

    db = DatabaseManager(csv_fallback_path=csv_file)
    raw_df, data_source = db.load_raw_inventory()

    clean_df, validation_report = validate_and_clean_data(raw_df)
    feat_df = engineer_inventory_features(clean_df)
    matrices = build_store_sku_matrices(feat_df)

    # Core Low-Rank Poisson Anomaly Detector
    poisson_detector = PoissonAnomalyDetector(
        rank=rank,
        l2_reg=l2_reg,
        max_iter=POISSON_MODEL_CONFIG["max_iter"],
        thresholds=thr,
        random_state=POISSON_MODEL_CONFIG["random_state"],
    ).fit(matrices)

    cell_anomalies = poisson_detector.score_store_sku_matrix(matrices, metadata_df=feat_df)
    scored_df = poisson_detector.score_records(feat_df)

    # Comparative Baselines
    rule_detector = RuleBasedDetector()
    rule_out = rule_detector.score_records(scored_df)
    scored_df["rule_pred"] = rule_out["rule_pred"]
    scored_df["rule_score"] = rule_out["rule_score"]

    iforest_detector = IsolationForestBaseline(contamination=contamination).fit(scored_df)
    if_out = iforest_detector.score_records(scored_df)
    scored_df["iforest_pred"] = if_out["iforest_pred"]
    scored_df["iforest_score"] = if_out["iforest_score"]

    # Loss Attribution & Recommendations
    attribution = run_full_attribution(scored_df)
    attributed_df: pd.DataFrame = attribution["attributed_df"]
    recommendations_df = generate_recommendations(attributed_df, cell_anomalies, attribution)

    # Evaluation (synthetic ground truth if present)
    evaluation_results = None
    if "is_anomaly_gt" in attributed_df.columns:
        evaluation_results = run_comparative_evaluation(
            attributed_df, save_report=save_artifacts, reports_dir=REPORTS_DIR
        )

    if save_artifacts:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)

        with open(MODELS_DIR / "poisson_detector.pkl", "wb") as f:
            pickle.dump(poisson_detector, f)
        with open(MODELS_DIR / "iforest_baseline.pkl", "wb") as f:
            pickle.dump(iforest_detector, f)

        cell_anomalies.to_csv(REPORTS_DIR / "store_sku_matrix_anomalies.csv", index=False)
        recommendations_df.to_csv(REPORTS_DIR / "recommendations.csv", index=False)

        sample_anoms = (
            attributed_df[attributed_df["is_anomaly_pred"] == 1]
            .sort_values(["anomaly_score", "estimated_financial_loss"], ascending=[False, False])
            .head(500)
        )
        sample_cols = [
            "transaction_id", "date", "store_id", "store_name", "product_id",
            "product_name", "category", "shift_name", "expected_closing_stock",
            "physical_closing_stock", "inventory_discrepancy", "observed_count",
            "expected_count", "prediction_difference", "poisson_deviance_residual",
            "anomaly_score", "anomaly_severity", "estimated_financial_loss",
            "attributed_cause", "attribution_evidence",
        ]
        sample_anoms[sample_cols].to_csv(REPORTS_DIR / "sample_anomaly_report.csv", index=False)

    db_status = {"backend": data_source, "status": "Read-only run (db write skipped)"}
    if persist_db:
        db_status = db.persist_pipeline_outputs(attributed_df)

    return {
        "data_source": data_source,
        "validation_report": validation_report,
        "matrices": matrices,
        "poisson_detector": poisson_detector,
        "iforest_detector": iforest_detector,
        "cell_anomalies": cell_anomalies,
        "scored_df": attributed_df,
        "attribution": attribution,
        "recommendations": recommendations_df,
        "evaluation": evaluation_results,
        "db_status": db_status,
    }
