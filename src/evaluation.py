"""
Phase 4B: Reproducible Model Evaluation & Comparative Benchmark.

Evaluates three detection approaches against synthetic ground-truth labels:
  1. Rule-Based ERP Threshold Detector
  2. Isolation Forest Baseline
  3. Research-Inspired Low-Rank Poisson Anomaly Detector

Disclaimer: All evaluation metrics below measure experimental performance on
synthetic ground-truth labels (`is_anomaly_gt`, `scenario_label`) generated for
prototype validation; they do not represent real-world retail deployment accuracy.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import REPORTS_DIR


def evaluate_single_detector(
    df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray,
    model_name: str,
) -> Dict[str, object]:
    """Compute classification, financial loss capture, and coverage metrics."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / max(1, fp + tn))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    try:
        auc = float(roc_auc_score(y_true, y_score))
    except ValueError:
        auc = float("nan")

    # Financial loss detected among true anomalous records
    gt_anom_mask = y_true == 1
    total_gt_loss = float(df.loc[gt_anom_mask, "estimated_financial_loss"].sum())
    detected_gt_loss = float(df.loc[gt_anom_mask & (y_pred == 1), "estimated_financial_loss"].sum())
    flagged_total_loss = float(df.loc[y_pred == 1, "estimated_financial_loss"].sum())
    loss_capture_pct = float((detected_gt_loss / max(1e-6, total_gt_loss)) * 100.0)

    # Coverage across stores and SKUs
    flagged_df = df.loc[y_pred == 1]
    store_cov = int(flagged_df["store_id"].nunique())
    sku_cov = int(flagged_df["product_id"].nunique())

    return {
        "model": model_name,
        "detected_anomalies": int(y_pred.sum()),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "true_negatives": int(tn),
        "false_negatives": int(fn),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "false_positive_rate": round(fpr, 4),
        "roc_auc": round(auc, 4),
        "detected_gt_loss": round(detected_gt_loss, 2),
        "total_gt_loss": round(total_gt_loss, 2),
        "loss_capture_pct": round(loss_capture_pct, 2),
        "flagged_total_loss": round(flagged_total_loss, 2),
        "stores_covered": store_cov,
        "skus_covered": sku_cov,
    }


def evaluate_by_scenario(
    df: pd.DataFrame,
    pred_cols: Dict[str, str],
) -> pd.DataFrame:
    """Compute per-scenario detection rate (recall on anomalies, FPR on normal)."""
    rows: List[Dict[str, object]] = []
    for scenario, sub in df.groupby("scenario_label"):
        row: Dict[str, object] = {
            "scenario_label": scenario,
            "record_count": int(len(sub)),
        }
        for model_name, col in pred_cols.items():
            row[f"{model_name}_flagged"] = int(sub[col].sum())
            row[f"{model_name}_rate_pct"] = round(float(sub[col].mean() * 100.0), 2)
        rows.append(row)

    # Also check Sudden demand spike false-positive resistance specifically
    if "scenario_detail" in df.columns:
        spike_sub = df[df["scenario_detail"] == "Sudden demand spike (normal accuracy)"]
        if not spike_sub.empty:
            spike_row: Dict[str, object] = {
                "scenario_label": "Normal: Sudden demand spike",
                "record_count": int(len(spike_sub)),
            }
            for model_name, col in pred_cols.items():
                spike_row[f"{model_name}_flagged"] = int(spike_sub[col].sum())
                spike_row[f"{model_name}_rate_pct"] = round(float(spike_sub[col].mean() * 100.0), 2)
            rows.append(spike_row)

    return pd.DataFrame(rows)


def run_comparative_evaluation(
    eval_df: pd.DataFrame,
    save_report: bool = True,
    reports_dir: Path | str = REPORTS_DIR,
) -> Dict[str, pd.DataFrame]:
    """
    Run comparative evaluation across Rule-Based, Isolation Forest, and
    Low-Rank Poisson models on a scored dataframe containing:
      - `is_anomaly_gt`
      - `rule_pred`, `rule_score`
      - `iforest_pred`, `iforest_score`
      - `is_anomaly_pred`, `anomaly_score`
    """
    y_true = eval_df["is_anomaly_gt"].to_numpy(dtype=int)

    metrics_list = [
        evaluate_single_detector(
            eval_df,
            y_true,
            eval_df["rule_pred"].to_numpy(dtype=int),
            eval_df["rule_score"].to_numpy(dtype=np.float64),
            "Rule-Based Threshold",
        ),
        evaluate_single_detector(
            eval_df,
            y_true,
            eval_df["iforest_pred"].to_numpy(dtype=int),
            eval_df["iforest_score"].to_numpy(dtype=np.float64),
            "Isolation Forest",
        ),
        evaluate_single_detector(
            eval_df,
            y_true,
            eval_df["is_anomaly_pred"].to_numpy(dtype=int),
            eval_df["anomaly_score"].to_numpy(dtype=np.float64),
            "Low-Rank Poisson",
        ),
    ]
    comparison_df = pd.DataFrame(metrics_list)

    scenario_df = evaluate_by_scenario(
        eval_df,
        pred_cols={
            "Rule": "rule_pred",
            "IForest": "iforest_pred",
            "Poisson": "is_anomaly_pred",
        },
    )

    if save_report:
        out_dir = Path(reports_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        comparison_df.to_csv(out_dir / "model_comparison.csv", index=False)
        scenario_df.to_csv(out_dir / "scenario_detection_breakdown.csv", index=False)
        _write_markdown_report(comparison_df, scenario_df, out_dir / "model_evaluation_report.md")

    return {"comparison": comparison_df, "scenario_breakdown": scenario_df}


def _write_markdown_report(
    comparison_df: pd.DataFrame,
    scenario_df: pd.DataFrame,
    output_path: Path,
) -> None:
    lines = [
        "# Model Evaluation Report — Project TX-MGT-01",
        "",
        "> **Prototype Evaluation Notice:** All metrics below are computed on synthetic ground-truth labels (`is_anomaly_gt`, `scenario_label`) to compare detection behavior under controlled retail shrinkage scenarios. They do not represent real-world production accuracy.",
        "",
        "## 1. Overall Detection & Financial Capture Comparison",
        "",
        "| Model | Detected | TP | FP | Precision | Recall | F1-Score | FPR | ROC-AUC | GT Loss Captured ($) | Capture % | Stores / SKUs |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in comparison_df.iterrows():
        lines.append(
            f"| {r['model']} | {r['detected_anomalies']:,} | {r['true_positives']:,} | "
            f"{r['false_positives']:,} | {r['precision']:.4f} | {r['recall']:.4f} | "
            f"{r['f1_score']:.4f} | {r['false_positive_rate']:.4f} | {r['roc_auc']:.4f} | "
            f"${r['detected_gt_loss']:,.2f} | {r['loss_capture_pct']:.2f}% | "
            f"{r['stores_covered']} / {r['skus_covered']} |"
        )

    lines.extend([
        "",
        "## 2. Detection Rate by Operational Scenario",
        "",
        "| Scenario | Records | Rule Flagged (%) | Isolation Forest Flagged (%) | Low-Rank Poisson Flagged (%) |",
        "|---|---:|---:|---:|---:|",
    ])
    for _, r in scenario_df.iterrows():
        lines.append(
            f"| {r['scenario_label']} | {r['record_count']:,} | "
            f"{r['Rule_flagged']:,} ({r['Rule_rate_pct']:.2f}%) | "
            f"{r['IForest_flagged']:,} ({r['IForest_rate_pct']:.2f}%) | "
            f"{r['Poisson_flagged']:,} ({r['Poisson_rate_pct']:.2f}%) |"
        )

    lines.extend([
        "",
        "## 3. Why Performance Differs Across Models",
        "",
        "- **Low-Rank Poisson Model:** Models expected baseline discrepancy rates across each Store x SKU pair via strictly positive low-rank log-rates (`exp(mu + a_i + b_j + u_i^T v_j)`). High-turnover stores naturally have slightly higher baseline counts without triggering false alarms, while localized shrinkage spikes yield sharp exact Poisson Z-scores and deviance residuals. It also avoids flagging sudden demand surges (`Normal: Sudden demand spike`) because demand volume alone does not inflate inventory discrepancy.",
        "- **Isolation Forest Baseline:** Operates globally across 12 scaled tabular features without modelling Store x SKU cross-sectional baselines. Because it isolates rare feature combinations (including extreme `units_sold` during demand spikes, unusual `stock_adjustment` values, or high-cost items), it typically produces higher false positives on normal operational surges and lower precision at a fixed contamination rate.",
        "- **Rule-Based Threshold:** Applies uniform unit/percentage cutoffs (`|discrepancy| >= 3` or `shrinkage_pct >= 5%`). This either generates excessive false positives on high-volume SKUs with normal +/-2 unit counting variance or misses moderate discrepancies in large-stock items.",
    ])

    output_path.write_text("\n".join(lines), encoding="utf-8")
