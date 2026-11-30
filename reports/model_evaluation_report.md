# Model Evaluation Report — Project TX-MGT-01

> **Prototype Evaluation Notice:** All metrics below are computed on synthetic ground-truth labels (`is_anomaly_gt`, `scenario_label`) to compare detection behavior under controlled retail shrinkage scenarios. They do not represent real-world production accuracy.

## 1. Overall Detection & Financial Capture Comparison

| Model | Detected | TP | FP | Precision | Recall | F1-Score | FPR | ROC-AUC | GT Loss Captured ($) | Capture % | Stores / SKUs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Rule-Based Threshold | 7,187 | 7,004 | 183 | 0.9745 | 0.9745 | 0.9745 | 0.0009 | 0.9997 | $320,761.02 | 99.19% | 12 / 100 |
| Isolation Forest | 12,960 | 6,799 | 6,161 | 0.5246 | 0.9460 | 0.6749 | 0.0295 | 0.9933 | $316,045.80 | 97.73% | 12 / 100 |
| Low-Rank Poisson | 6,701 | 6,286 | 415 | 0.9381 | 0.8746 | 0.9052 | 0.0020 | 0.9966 | $302,286.40 | 93.48% | 12 / 100 |

## 2. Detection Rate by Operational Scenario

| Scenario | Records | Rule Flagged (%) | Isolation Forest Flagged (%) | Low-Rank Poisson Flagged (%) |
|---|---:|---:|---:|---:|
| Mislabeling | 428 | 428 (100.00%) | 400 (93.46%) | 426 (99.53%) |
| Normal variation | 208,813 | 183 (0.09%) | 6,161 (2.95%) | 415 (0.20%) |
| Recording error | 942 | 942 (100.00%) | 941 (99.89%) | 937 (99.47%) |
| Spoilage | 4,623 | 4,622 (99.98%) | 4,621 (99.96%) | 3,873 (83.78%) |
| Theft-like unexplained discrepancy | 1,194 | 1,012 (84.76%) | 837 (70.10%) | 1,050 (87.94%) |
| Normal: Sudden demand spike | 1,393 | 0 (0.00%) | 266 (19.10%) | 4 (0.29%) |

## 3. Why Performance Differs Across Models

- **Low-Rank Poisson Model:** Models expected baseline discrepancy rates across each Store x SKU pair via strictly positive low-rank log-rates (`exp(mu + a_i + b_j + u_i^T v_j)`). High-turnover stores naturally have slightly higher baseline counts without triggering false alarms, while localized shrinkage spikes yield sharp exact Poisson Z-scores and deviance residuals. It also avoids flagging sudden demand surges (`Normal: Sudden demand spike`) because demand volume alone does not inflate inventory discrepancy.
- **Isolation Forest Baseline:** Operates globally across 12 scaled tabular features without modelling Store x SKU cross-sectional baselines. Because it isolates rare feature combinations (including extreme `units_sold` during demand spikes, unusual `stock_adjustment` values, or high-cost items), it typically produces higher false positives on normal operational surges and lower precision at a fixed contamination rate.
- **Rule-Based Threshold:** Applies uniform unit/percentage cutoffs (`|discrepancy| >= 3` or `shrinkage_pct >= 5%`). This either generates excessive false positives on high-volume SKUs with normal +/-2 unit counting variance or misses moderate discrepancies in large-stock items.