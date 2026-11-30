"""
Page 4: High-Risk Inventory — Expiring Stock, Unusual Movements, & Financial Exposure.
"""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from src.ui_helpers import apply_enterprise_theme, render_kpi_card, render_sidebar_controls, style_plotly

st.set_page_config(page_title="High-Risk Inventory | TX-MGT-01", layout="wide")
apply_enterprise_theme()
data = render_sidebar_controls()

scored_df = data["scored_df"]
cell_df = data["cell_anomalies"]
prod_attr = data["attribution"]["product_attribution"]

st.title("High-Risk Inventory")
st.caption("High-exposure products, expiring perishable inventory, abnormal stock movements, and recurring Store-SKU risk")

high_risk_cells = cell_df[cell_df["anomaly_severity"].isin(["High Risk", "Critical Risk"])]
expiring_df = scored_df[scored_df["days_to_expiry"] <= 2].copy()
unusual_moves = scored_df[
    (scored_df["adjustment_ratio"] >= 0.04)
    | (scored_df["negative_adjustment_flag"] == 1)
    | (scored_df["anomaly_severity"].isin(["High Risk", "Critical Risk"]))
].copy()

k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card("High/Critical Store-SKUs", f"{len(high_risk_cells):,}", "Cross-sectional Poisson matrix alerts")
with k2:
    render_kpi_card("Expiring Inventory Loss", f"${expiring_df['estimated_financial_loss'].sum():,.2f}", f"{len(expiring_df):,} near-expiry/expired records")
with k3:
    render_kpi_card("Unusual Movement Exposure", f"${unusual_moves['estimated_financial_loss'].sum():,.2f}", f"{len(unusual_moves):,} flagged stock movement records")
with k4:
    top_sku_loss = float(prod_attr.iloc[0]["estimated_financial_loss"])
    render_kpi_card("Top Exposed SKU Loss", f"${top_sku_loss:,.2f}", f"{prod_attr.iloc[0]['product_name']}")

c1, c2 = st.columns(2)
with c1:
    freq_prods = prod_attr.sort_values("detected_anomalies", ascending=False).head(15)
    fig_freq = px.bar(
        freq_prods.sort_values("detected_anomalies", ascending=True),
        x="detected_anomalies",
        y="product_name",
        orientation="h",
        color="estimated_financial_loss",
        color_continuous_scale="Reds",
        title="Top 15 Frequently Affected Products (Anomaly Count & Loss $)",
        labels={"detected_anomalies": "Detected Anomaly Events", "product_name": "Product"},
    )
    st.plotly_chart(style_plotly(fig_freq, height=450), use_container_width=True)

with c2:
    exp_cat = (
        expiring_df.groupby("category", as_index=False)
        .agg(
            near_expiry_loss=("estimated_financial_loss", "sum"),
            near_expiry_units=("positive_discrepancy", "sum"),
        )
        .sort_values("near_expiry_loss", ascending=False)
    )
    fig_exp = px.bar(
        exp_cat,
        x="category",
        y="near_expiry_loss",
        color="near_expiry_units",
        color_continuous_scale="Oranges",
        title="Near-Expiry & Expired Inventory Financial Exposure ($)",
        labels={"category": "Category", "near_expiry_loss": "Estimated Loss ($)", "near_expiry_units": "Missing/Spoiled Units"},
    )
    fig_exp.update_xaxes(tickangle=-25)
    st.plotly_chart(style_plotly(fig_exp, height=450), use_container_width=True)

st.subheader("High-Risk Store × SKU Pockets (Cross-Sectional Poisson Alerts)")
st.dataframe(
    high_risk_cells[[
        "store_id", "store_name", "product_id", "product_name", "category",
        "observed_count", "expected_count", "poisson_deviance_residual",
        "anomaly_score", "anomaly_severity", "estimated_financial_loss",
    ]],
    use_container_width=True,
    hide_index=True,
)

st.subheader("Recent Unusual Stock Movements & Abnormal Adjustments")
st.dataframe(
    unusual_moves.sort_values(["anomaly_score", "adjustment_ratio"], ascending=[False, False])[[
        "transaction_id", "date", "store_id", "product_id", "product_name",
        "opening_stock", "stock_received", "units_sold", "stock_adjustment",
        "inventory_discrepancy", "days_to_expiry", "anomaly_severity",
        "estimated_financial_loss", "attributed_cause",
    ]].head(200),
    use_container_width=True,
    hide_index=True,
)
