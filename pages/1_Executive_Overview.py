"""
Page 1: Executive Overview — Chain-wide Shrinkage KPIs and Macro Trends.
"""

from __future__ import annotations

import numpy as np
import plotly.express as px
import streamlit as st

from src.ui_helpers import apply_enterprise_theme, render_kpi_card, render_sidebar_controls, style_plotly

st.set_page_config(page_title="Executive Overview | TX-MGT-01", layout="wide")
apply_enterprise_theme()
data = render_sidebar_controls()

scored_df = data["scored_df"]
attr = data["attribution"]
store_attr = attr["store_attribution"]
cat_attr = attr["category_attribution"]
monthly_df = attr["time_attribution"]["monthly"]

st.title("Executive Overview")
st.caption("Chain-wide inventory exposure, shrinkage trends, and high-risk store/category diagnostics")

# Compute KPIs
latest_date = scored_df["date"].max()
latest_inv_value = float(scored_df.loc[scored_df["date"] == latest_date, "inventory_value"].sum())
avg_daily_inv_value = float(scored_df.groupby("date")["inventory_value"].sum().mean())
total_loss = float(scored_df["estimated_financial_loss"].sum())
total_surplus_val = float(scored_df["surplus_value"].sum())
total_pos_units = int(scored_df["positive_discrepancy"].sum())
total_avail_units = int(scored_df["total_available_units"].sum())
shrink_pct = (total_pos_units / max(1, total_avail_units)) * 100.0

affected_products = int(scored_df.loc[scored_df["is_anomaly_pred"] == 1, "product_id"].nunique())
median_store_shrink = float(store_attr["shrinkage_pct"].median())
high_risk_stores = int((store_attr["shrinkage_pct"] > median_store_shrink * 1.15).sum())
total_anomalies = int(scored_df["is_anomaly_pred"].sum())

k1, k2, k3, k4, k5, k6 = st.columns(6)
with k1:
    render_kpi_card("Total Inventory Value", f"${latest_inv_value:,.0f}", f"Daily avg: ${avg_daily_inv_value:,.0f}")
with k2:
    render_kpi_card("Total Est. Shrinkage", f"${total_loss:,.0f}", f"Surplus overage: ${total_surplus_val:,.0f}")
with k3:
    render_kpi_card("Shrinkage Percentage", f"{shrink_pct:.2f}%", f"{total_pos_units:,} missing units")
with k4:
    render_kpi_card("Affected Products", f"{affected_products}", f"Out of {scored_df['product_id'].nunique()} SKUs")
with k5:
    render_kpi_card("High-Risk Stores", f"{high_risk_stores}", f"Out of {len(store_attr)} stores (>1.15x median)")
with k6:
    render_kpi_card("Detected Anomalies", f"{total_anomalies:,}", f"{(total_anomalies / len(scored_df) * 100):.2f}% of records")

st.markdown("---")

c1, c2 = st.columns(2)
with c1:
    fig_month = px.line(
        monthly_df,
        x="year_month",
        y="estimated_financial_loss",
        markers=True,
        title="Monthly Inventory Loss Trend ($)",
        labels={"year_month": "Month", "estimated_financial_loss": "Estimated Loss ($)"},
    )
    fig_month.update_traces(line=dict(color="#0f4c81", width=3), marker=dict(size=8))
    st.plotly_chart(style_plotly(fig_month), use_container_width=True)

with c2:
    fig_store = px.bar(
        store_attr.sort_values("estimated_financial_loss", ascending=True),
        x="estimated_financial_loss",
        y="store_name",
        orientation="h",
        color="shrinkage_pct",
        color_continuous_scale="YlOrRd",
        title="Store-Wise Estimated Loss ($) & Shrinkage Rate (%)",
        labels={"estimated_financial_loss": "Estimated Loss ($)", "store_name": "Store", "shrinkage_pct": "Shrinkage %"},
    )
    st.plotly_chart(style_plotly(fig_store), use_container_width=True)

c3, c4 = st.columns(2)
with c3:
    fig_cat = px.bar(
        cat_attr.sort_values("estimated_financial_loss", ascending=False),
        x="category",
        y="estimated_financial_loss",
        color="shrinkage_pct",
        color_continuous_scale="Blues",
        title="Category-Wise Shrinkage Loss ($)",
        labels={"category": "Category", "estimated_financial_loss": "Estimated Loss ($)", "shrinkage_pct": "Shrinkage %"},
    )
    fig_cat.update_xaxes(tickangle=-25)
    st.plotly_chart(style_plotly(fig_cat), use_container_width=True)

with c4:
    nonzero_disc = scored_df[scored_df["inventory_discrepancy"] != 0].copy()
    nonzero_disc["Discrepancy Type"] = np.where(
        nonzero_disc["inventory_discrepancy"] > 0,
        "Missing Stock (+ Discrepancy / Loss)",
        "Surplus / Overage (- Discrepancy)",
    )
    clipped_disc = nonzero_disc[nonzero_disc["inventory_discrepancy"].between(-20, 20)]
    fig_dist = px.histogram(
        clipped_disc,
        x="inventory_discrepancy",
        color="Discrepancy Type",
        nbins=41,
        color_discrete_map={
            "Missing Stock (+ Discrepancy / Loss)": "#dc2626",
            "Surplus / Overage (- Discrepancy)": "#0284c7",
        },
        title="Non-Zero Inventory Discrepancy Distribution (Units)",
        labels={"inventory_discrepancy": "Expected - Physical Closing Stock (Units)"},
    )
    st.plotly_chart(style_plotly(fig_dist), use_container_width=True)
