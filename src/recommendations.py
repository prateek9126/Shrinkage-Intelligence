"""
Phase 5B: Evidence-Backed Retail Loss-Prevention Recommendations Engine.

Generates prioritized, actionable operational recommendations directly from
observed Low-Rank Poisson anomalies and loss attribution diagnostics.
Every recommendation cites supporting stores, SKUs, categories, anomaly
counts, and estimated financial exposure.
"""

from __future__ import annotations

from typing import Dict, List

import pandas as pd


def generate_recommendations(
    scored_df: pd.DataFrame,
    cell_matrix_df: pd.DataFrame,
    attribution: Dict[str, object],
) -> pd.DataFrame:
    """
    Generate structured, data-supported operational recommendations.
    """
    recs: List[Dict[str, object]] = []

    store_attr: pd.DataFrame = attribution["store_attribution"]
    prod_attr: pd.DataFrame = attribution["product_attribution"]
    shift_attr: pd.DataFrame = attribution["shift_attribution"]
    time_daily: pd.DataFrame = attribution["time_attribution"]["daily"]

    anom_df = scored_df[scored_df["is_anomaly_pred"] == 1].copy()

    # 1. Top High-Shrinkage Stores (above median shrinkage %)
    median_shrink = float(store_attr["shrinkage_pct"].median())
    for _, row in store_attr.head(3).iterrows():
        if float(row["shrinkage_pct"]) > median_shrink:
            recs.append(
                {
                    "priority": "High",
                    "focus_area": "Store Audit & Cycle Counting",
                    "target": f"{row['store_name']} ({row['store_id']})",
                    "estimated_exposure": round(float(row["estimated_financial_loss"]), 2),
                    "supporting_evidence": (
                        f"Shrinkage rate {row['shrinkage_pct']:.2f}% (chain median {median_shrink:.2f}%), "
                        f"{int(row['detected_anomalies']):,} detected anomalies, "
                        f"total estimated loss ${row['estimated_financial_loss']:,.2f}."
                    ),
                    "recommended_action": (
                        f"Schedule weekly blind cycle counts on top-10 discrepant SKUs at {row['store_name']} "
                        f"and review POS/receiving reconciliation logs."
                    ),
                }
            )

    # 2. Critical Store-SKU Cross-Sectional Poisson Hotspots
    crit_cells = cell_matrix_df[cell_matrix_df["anomaly_severity"] == "Critical Risk"].head(3)
    for _, row in crit_cells.iterrows():
        recs.append(
            {
                "priority": "Critical",
                "focus_area": "Store-SKU Pocket Investigation",
                "target": f"{row['store_id']} x {row.get('product_name', row['product_id'])}",
                "estimated_exposure": round(float(row["estimated_financial_loss"]), 2),
                "supporting_evidence": (
                    f"Observed {int(row['observed_count'])} missing units vs. expected {row['expected_count']:.1f} "
                    f"(Poisson deviance={row['poisson_deviance_residual']:.2f}, score={row['anomaly_score']:.2f})."
                ),
                "recommended_action": (
                    f"Conduct targeted shelf-to-backroom audit for {row['product_id']} at {row['store_id']} "
                    f"and verify high-value display security / replenishment check-ins."
                ),
            }
        )

    # 3. Spoilage / Near-Expiry Loss Mitigation
    spoil_df = anom_df[anom_df["attributed_cause"] == "Spoilage / Expiry"]
    if not spoil_df.empty:
        spoil_cat = (
            spoil_df.groupby("category", as_index=False)
            .agg(loss=("estimated_financial_loss", "sum"), events=("transaction_id", "count"))
            .sort_values("loss", ascending=False)
        )
        top_spoil = spoil_cat.iloc[0]
        recs.append(
            {
                "priority": "High",
                "focus_area": "Expiry & Markdown Controls",
                "target": f"{top_spoil['category']} (Perishable Cold-Chain)",
                "estimated_exposure": round(float(top_spoil["loss"]), 2),
                "supporting_evidence": (
                    f"{int(top_spoil['events']):,} anomalous spoilage/expiry events detected in {top_spoil['category']} "
                    f"totaling ${top_spoil['loss']:,.2f} (total chain spoilage anomaly loss: ${spoil_df['estimated_financial_loss'].sum():,.2f})."
                ),
                "recommended_action": (
                    "Enforce FEFO (First-Expired, First-Out) rotation checks at 48-hour expiry horizon, "
                    "automate markdown triggers, and mandate timely write-off entry in stock_adjustment."
                ),
            }
        )

    # 4. Stock Recording Error & Adjustment Governance
    rec_err_df = anom_df[anom_df["attributed_cause"] == "Stock Recording Error"]
    if not rec_err_df.empty:
        top_rec_store = (
            rec_err_df.groupby(["store_id", "store_name"], as_index=False)
            .agg(events=("transaction_id", "count"), loss=("estimated_financial_loss", "sum"))
            .sort_values("events", ascending=False)
            .iloc[0]
        )
        recs.append(
            {
                "priority": "Medium",
                "focus_area": "Adjustment Sign & ERP Controls",
                "target": f"Chain-wide Adjustment Workflow (Top: {top_rec_store['store_name']})",
                "estimated_exposure": round(float(rec_err_df["estimated_financial_loss"].sum()), 2),
                "supporting_evidence": (
                    f"{len(rec_err_df):,} anomalies linked to abnormal/negative stock adjustments "
                    f"(surplus value: ${rec_err_df['surplus_value'].sum():,.2f}; "
                    f"highest frequency at {top_rec_store['store_id']} with {int(top_rec_store['events'])} events)."
                ),
                "recommended_action": (
                    "Add dual-approval and sign-validation prompts in inventory software for manual adjustments "
                    "exceeding 4% of available stock."
                ),
            }
        )

    # 5. Mislabeling & Scan-Swap Verification
    mis_df = anom_df[anom_df["attributed_cause"] == "Mislabeling"]
    if not mis_df.empty:
        top_mis_cat = (
            mis_df.groupby("category", as_index=False)
            .agg(events=("transaction_id", "count"), loss=("estimated_financial_loss", "sum"))
            .sort_values("events", ascending=False)
            .iloc[0]
        )
        recs.append(
            {
                "priority": "Medium",
                "focus_area": "Barcode & SKU Labeling Integrity",
                "target": f"{top_mis_cat['category']} Variant SKUs",
                "estimated_exposure": round(float(mis_df["estimated_financial_loss"].sum()), 2),
                "supporting_evidence": (
                    f"{len(mis_df):,} paired opposite-sign discrepancy events detected "
                    f"(leading category: {top_mis_cat['category']} with {int(top_mis_cat['events'])} events)."
                ),
                "recommended_action": (
                    "Audit shelf-tag barcodes and checkout PLU mappings for look-alike SKU variants "
                    "(e.g., regular vs. zero-sugar or fresh vs. sensitive pack variants)."
                ),
            }
        )

    # 6. Operational Shift-Window Verification (No employee blame)
    top_shift = shift_attr.iloc[0]
    recs.append(
        {
            "priority": "Medium",
            "focus_area": "Shift Handover & Receiving Verification",
            "target": f"{top_shift['shift_name']} Shift Operations ({top_shift['shift_id']})",
            "estimated_exposure": round(float(top_shift["estimated_financial_loss"]), 2),
            "supporting_evidence": (
                f"{top_shift['shift_name']} shift shows the highest unexplained discrepancy rate "
                f"({top_shift['unexplained_rate_pct']:.2f}%, {int(top_shift['unexplained_events']):,} events). "
                f"Operational process correlation only — not evidence of individual misconduct."
            ),
            "recommended_action": (
                f"Standardize receiving sign-offs and end-of-shift inventory handover counts during "
                f"{top_shift['shift_name']} operations."
            ),
        }
    )

    # 7. High-Loss Product Focus
    top_prod = prod_attr.iloc[0]
    recs.append(
        {
            "priority": "High",
            "focus_area": "High-Value SKU Protection",
            "target": f"{top_prod['product_name']} ({top_prod['product_id']})",
            "estimated_exposure": round(float(top_prod["estimated_financial_loss"]), 2),
            "supporting_evidence": (
                f"Rank #1 SKU by financial loss (${top_prod['estimated_financial_loss']:,.2f}), "
                f"{int(top_prod['positive_discrepancy_units']):,} missing units across {int(top_prod['detected_anomalies']):,} anomalies."
            ),
            "recommended_action": (
                f"Implement daily spot-counts and supplier delivery quantity verification for {top_prod['product_id']}."
            ),
        }
    )

    # 8. Unusual Time Window Review
    unusual_days = time_daily[time_daily["is_unusual_window"]]
    if not unusual_days.empty:
        peak_day = unusual_days.sort_values("estimated_financial_loss", ascending=False).iloc[0]
        recs.append(
            {
                "priority": "Low",
                "focus_area": "Peak Loss Window Audit",
                "target": f"Peak Loss Date {pd.to_datetime(peak_day['date']).strftime('%Y-%m-%d')}",
                "estimated_exposure": round(float(peak_day["estimated_financial_loss"]), 2),
                "supporting_evidence": (
                    f"{len(unusual_days)} days exceeded +2.0 SD daily loss threshold; peak day reached "
                    f"${peak_day['estimated_financial_loss']:,.2f} (z={peak_day['loss_zscore']:.2f})."
                ),
                "recommended_action": (
                    "Cross-check promotional surges and bulk supplier deliveries on peak-zscore dates against late receiving postings."
                ),
            }
        )

    rec_df = pd.DataFrame(recs)
    priority_rank = {"Critical": 0, "High": 1, "Medium": 2, "Low": 3}
    rec_df["_rank"] = rec_df["priority"].map(priority_rank).fillna(9)
    return rec_df.sort_values(["_rank", "estimated_exposure"], ascending=[True, False]).drop(columns=["_rank"]).reset_index(drop=True)
