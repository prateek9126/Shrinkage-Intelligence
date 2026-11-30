"""
Phase 5A: Inventory Loss Attribution Engine.

Explains WHERE, WHEN, and WHY discrepancies occur across:
  A. Store-wise attribution (ranked by shrinkage % and estimated financial loss)
  B. Product-wise attribution (ranked by financial loss and anomaly frequency)
  C. Category-wise attribution (across all 10 grocery & FMCG categories)
  D. Time-based attribution (daily, weekly, monthly trends & anomalous windows)
  E. Shift-wise attribution (Morning, Afternoon, Night — purely operational;
     never attributes misconduct to individual employees)
  F. Potential Cause attribution using operational signals (Spoilage/Expiry,
     Mislabeling, Stock Recording Error, Unexplained Discrepancy, Normal
     Variation, or Unknown when evidence is insufficient) with explicit
     supporting evidence strings.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd


def attribute_potential_causes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Assign a suggested operational cause (`attributed_cause`) and human-readable
    `attribution_evidence` using only observable operational signals (no ground-truth
    label leakage). Classifies ambiguous anomalies as 'Unknown'.
    """
    out = df.copy()

    pos_disc = out["positive_discrepancy"].to_numpy()
    neg_disc = out["negative_discrepancy"].to_numpy()
    abs_disc = out["abs_discrepancy"].to_numpy()
    days_exp = out["days_to_expiry"].to_numpy()
    dmg_gap = out["unadjusted_damage_gap"].to_numpy()
    dmg_qty = out["damaged_quantity"].to_numpy()
    ret_qty = out["returned_quantity"].to_numpy()
    adj = out["stock_adjustment"].to_numpy()
    adj_ratio = out["adjustment_ratio"].to_numpy()
    paired_flag = out["paired_opposite_discrepancy_flag"].to_numpy()
    is_anom = (
        out["is_anomaly_pred"].to_numpy()
        if "is_anomaly_pred" in out.columns
        else (abs_disc >= 3).astype(int)
    )

    perishable_cats = {"Dairy & Chilled", "Fresh Produce", "Bakery", "Meat & Seafood"}
    is_perishable = out["category"].isin(perishable_cats).to_numpy()

    causes = np.full(len(out), "Unknown", dtype=object)
    evidences = np.full(len(out), "Insufficient operational signals to isolate root cause.", dtype=object)

    # 1. Normal variation (non-anomalous / minor variance)
    normal_mask = (is_anom == 0) & (abs_disc <= 2)
    causes[normal_mask] = "Normal Variation"
    evidences[normal_mask] = "Discrepancy within expected low-rank Poisson baseline."

    # 2. Stock Recording Error (abnormal negative adjustment or high adjustment ratio)
    rec_err_mask = (
        ((adj < 0) & (abs_disc >= 3))
        | ((adj_ratio >= 0.04) & (abs_disc >= 3) & (dmg_qty == 0) & (paired_flag == 0))
    )
    causes[rec_err_mask] = "Stock Recording Error"

    # 3. Mislabeling (paired opposite-sign discrepancy in same store/category/date)
    mislabel_mask = (~rec_err_mask) & (
        (paired_flag == 1)
        | ((neg_disc >= 3) & (ret_qty >= 1) & (adj == 0) & (dmg_qty == 0))
    )
    causes[mislabel_mask] = "Mislabeling"

    # 4. Spoilage / Expiry (near-expiry or expired perishable + unadjusted damage)
    spoilage_mask = (
        (~rec_err_mask)
        & (~mislabel_mask)
        & (pos_disc >= 2)
        & (
            ((days_exp <= 2) & is_perishable & (dmg_qty >= 1))
            | ((dmg_gap >= 2) & is_perishable)
            | (days_exp < 0)
        )
    )
    causes[spoilage_mask] = "Spoilage / Expiry"

    # 5. Unexplained Discrepancy (clear anomaly without spoilage, adjustment, or mislabeling signals)
    unexplained_mask = (
        (~rec_err_mask)
        & (~mislabel_mask)
        & (~spoilage_mask)
        & (is_anom == 1)
        & (pos_disc >= 2)
        & (dmg_qty == 0)
        & (adj == 0)
        & (days_exp > 2)
    )
    causes[unexplained_mask] = "Unexplained Discrepancy"

    # Build human-readable evidence strings for non-normal rows
    for idx in np.where(~normal_mask)[0]:
        c = causes[idx]
        if c == "Stock Recording Error":
            evidences[idx] = (
                f"Abnormal stock_adjustment={adj[idx]} (adj_ratio={adj_ratio[idx]:.2%}) "
                f"paired with discrepancy={int(out['inventory_discrepancy'].iloc[idx])}."
            )
        elif c == "Mislabeling":
            evidences[idx] = (
                f"Opposite-sign SKU discrepancy in same store/category/date; "
                f"discrepancy={int(out['inventory_discrepancy'].iloc[idx])}, returns={ret_qty[idx]}, damage=0."
            )
        elif c == "Spoilage / Expiry":
            evidences[idx] = (
                f"Days to expiry={days_exp[idx]}, damaged_qty={dmg_qty[idx]}, "
                f"unadjusted_damage_gap={dmg_gap[idx]} in perishable category."
            )
        elif c == "Unexplained Discrepancy":
            evidences[idx] = (
                f"Missing {pos_disc[idx]} units with zero recorded damage, zero stock adjustment, "
                f"and {days_exp[idx]} days remaining shelf life."
            )
        else:
            evidences[idx] = (
                f"Discrepancy={int(out['inventory_discrepancy'].iloc[idx])} units, "
                f"damage={dmg_qty[idx]}, adj={adj[idx]}, days_to_expiry={days_exp[idx]} — "
                f"signals inconclusive (classified Unknown)."
            )

    out["attributed_cause"] = causes
    out["attribution_evidence"] = evidences
    return out


def compute_store_attribution(df: pd.DataFrame) -> pd.DataFrame:
    """Rank stores by shrinkage percentage and estimated financial loss."""
    grp = df.groupby(["store_id", "store_name", "location"], as_index=False).agg(
        total_records=("transaction_id", "count"),
        total_available_units=("total_available_units", "sum"),
        total_units_sold=("units_sold", "sum"),
        positive_discrepancy_units=("positive_discrepancy", "sum"),
        negative_discrepancy_units=("negative_discrepancy", "sum"),
        estimated_financial_loss=("estimated_financial_loss", "sum"),
        surplus_value=("surplus_value", "sum"),
        total_inventory_value=("inventory_value", "mean"),
        detected_anomalies=("is_anomaly_pred", "sum") if "is_anomaly_pred" in df.columns else ("abs_discrepancy", lambda s: int((s >= 3).sum())),
    )
    grp["shrinkage_pct"] = np.round(
        (grp["positive_discrepancy_units"] / np.maximum(1, grp["total_available_units"])) * 100.0,
        3,
    )
    grp["anomaly_rate_pct"] = np.round(
        (grp["detected_anomalies"] / np.maximum(1, grp["total_records"])) * 100.0,
        2,
    )
    grp["estimated_financial_loss"] = np.round(grp["estimated_financial_loss"], 2)
    grp["surplus_value"] = np.round(grp["surplus_value"], 2)
    return grp.sort_values("shrinkage_pct", ascending=False).reset_index(drop=True)


def compute_product_attribution(df: pd.DataFrame) -> pd.DataFrame:
    """Rank SKUs by estimated financial loss and anomaly frequency."""
    grp = df.groupby(["product_id", "product_name", "category", "supplier_id"], as_index=False).agg(
        unit_cost=("unit_cost", "first"),
        total_units_sold=("units_sold", "sum"),
        total_available_units=("total_available_units", "sum"),
        positive_discrepancy_units=("positive_discrepancy", "sum"),
        negative_discrepancy_units=("negative_discrepancy", "sum"),
        estimated_financial_loss=("estimated_financial_loss", "sum"),
        detected_anomalies=("is_anomaly_pred", "sum") if "is_anomaly_pred" in df.columns else ("abs_discrepancy", lambda s: int((s >= 3).sum())),
        affected_days=("positive_discrepancy", lambda s: int((s > 0).sum())),
    )
    grp["shrinkage_pct"] = np.round(
        (grp["positive_discrepancy_units"] / np.maximum(1, grp["total_available_units"])) * 100.0,
        3,
    )
    grp["estimated_financial_loss"] = np.round(grp["estimated_financial_loss"], 2)
    return grp.sort_values("estimated_financial_loss", ascending=False).reset_index(drop=True)


def compute_category_attribution(df: pd.DataFrame) -> pd.DataFrame:
    """Compare shrinkage and financial loss across all product categories."""
    grp = df.groupby("category", as_index=False).agg(
        sku_count=("product_id", "nunique"),
        total_units_sold=("units_sold", "sum"),
        total_available_units=("total_available_units", "sum"),
        positive_discrepancy_units=("positive_discrepancy", "sum"),
        negative_discrepancy_units=("negative_discrepancy", "sum"),
        estimated_financial_loss=("estimated_financial_loss", "sum"),
        surplus_value=("surplus_value", "sum"),
        detected_anomalies=("is_anomaly_pred", "sum") if "is_anomaly_pred" in df.columns else ("abs_discrepancy", lambda s: int((s >= 3).sum())),
    )
    grp["shrinkage_pct"] = np.round(
        (grp["positive_discrepancy_units"] / np.maximum(1, grp["total_available_units"])) * 100.0,
        3,
    )
    grp["loss_share_pct"] = np.round(
        (grp["estimated_financial_loss"] / max(1e-6, grp["estimated_financial_loss"].sum())) * 100.0,
        2,
    )
    grp["estimated_financial_loss"] = np.round(grp["estimated_financial_loss"], 2)
    return grp.sort_values("estimated_financial_loss", ascending=False).reset_index(drop=True)


def compute_time_attribution(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Analyze daily, weekly, and monthly loss trends and flag unusual time windows."""
    daily = df.groupby("date", as_index=False).agg(
        positive_discrepancy_units=("positive_discrepancy", "sum"),
        negative_discrepancy_units=("negative_discrepancy", "sum"),
        estimated_financial_loss=("estimated_financial_loss", "sum"),
        units_sold=("units_sold", "sum"),
        detected_anomalies=("is_anomaly_pred", "sum") if "is_anomaly_pred" in df.columns else ("abs_discrepancy", lambda s: int((s >= 3).sum())),
    )
    daily = daily.sort_values("date").reset_index(drop=True)
    mean_loss = float(daily["estimated_financial_loss"].mean())
    std_loss = max(1.0, float(daily["estimated_financial_loss"].std()))
    daily["loss_zscore"] = np.round((daily["estimated_financial_loss"] - mean_loss) / std_loss, 2)
    daily["is_unusual_window"] = daily["loss_zscore"] >= 2.0

    weekly = df.groupby("year_week", as_index=False).agg(
        positive_discrepancy_units=("positive_discrepancy", "sum"),
        estimated_financial_loss=("estimated_financial_loss", "sum"),
        detected_anomalies=("is_anomaly_pred", "sum") if "is_anomaly_pred" in df.columns else ("abs_discrepancy", lambda s: int((s >= 3).sum())),
    )
    monthly = df.groupby("year_month", as_index=False).agg(
        positive_discrepancy_units=("positive_discrepancy", "sum"),
        negative_discrepancy_units=("negative_discrepancy", "sum"),
        estimated_financial_loss=("estimated_financial_loss", "sum"),
        units_sold=("units_sold", "sum"),
        detected_anomalies=("is_anomaly_pred", "sum") if "is_anomaly_pred" in df.columns else ("abs_discrepancy", lambda s: int((s >= 3).sum())),
    )
    return {"daily": daily, "weekly": weekly, "monthly": monthly}


def compute_shift_attribution(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compare discrepancies across Morning, Afternoon, and Night shifts.

    Note: Shift-level metrics reflect operational workflow timing (receiving,
    restocking, closing counts) and MUST NOT be used to attribute misconduct
    to individual employees.
    """
    work = df.copy()
    if "attributed_cause" not in work.columns:
        work = attribute_potential_causes(work)

    work["is_unexplained"] = (work["attributed_cause"] == "Unexplained Discrepancy").astype(int)

    grp = work.groupby(["shift_id", "shift_name"], as_index=False).agg(
        total_records=("transaction_id", "count"),
        positive_discrepancy_units=("positive_discrepancy", "sum"),
        estimated_financial_loss=("estimated_financial_loss", "sum"),
        detected_anomalies=("is_anomaly_pred", "sum") if "is_anomaly_pred" in work.columns else ("abs_discrepancy", lambda s: int((s >= 3).sum())),
        unexplained_events=("is_unexplained", "sum"),
    )
    grp["anomaly_rate_pct"] = np.round(
        (grp["detected_anomalies"] / np.maximum(1, grp["total_records"])) * 100.0, 2
    )
    grp["unexplained_rate_pct"] = np.round(
        (grp["unexplained_events"] / np.maximum(1, grp["total_records"])) * 100.0, 2
    )
    grp["estimated_financial_loss"] = np.round(grp["estimated_financial_loss"], 2)
    return grp.sort_values("unexplained_rate_pct", ascending=False).reset_index(drop=True)


def compute_store_category_heatmap(df: pd.DataFrame) -> pd.DataFrame:
    """Build Store x Category matrix of estimated financial loss ($)."""
    piv = df.pivot_table(
        index="store_name",
        columns="category",
        values="estimated_financial_loss",
        aggfunc="sum",
        fill_value=0.0,
    )
    return np.round(piv, 2)


def run_full_attribution(df: pd.DataFrame) -> Dict[str, object]:
    """Execute the complete loss attribution suite on scored inventory records."""
    attributed_df = attribute_potential_causes(df)
    cause_summary = attributed_df.groupby("attributed_cause", as_index=False).agg(
        record_count=("transaction_id", "count"),
        positive_discrepancy_units=("positive_discrepancy", "sum"),
        negative_discrepancy_units=("negative_discrepancy", "sum"),
        estimated_financial_loss=("estimated_financial_loss", "sum"),
    ).sort_values("estimated_financial_loss", ascending=False).reset_index(drop=True)

    return {
        "attributed_df": attributed_df,
        "store_attribution": compute_store_attribution(attributed_df),
        "product_attribution": compute_product_attribution(attributed_df),
        "category_attribution": compute_category_attribution(attributed_df),
        "time_attribution": compute_time_attribution(attributed_df),
        "shift_attribution": compute_shift_attribution(attributed_df),
        "store_category_heatmap": compute_store_category_heatmap(attributed_df),
        "cause_summary": cause_summary,
    }
