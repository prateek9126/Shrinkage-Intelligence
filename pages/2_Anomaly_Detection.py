"""
Page 2: AI Anomaly Detection — Cross-Sectional Store x SKU Poisson Model & Record Explorer.
"""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from src.anomaly_detection import SEVERITY_ORDER
from src.ui_helpers import RISK_COLORS, apply_enterprise_theme, render_kpi_card, render_sidebar_controls, style_plotly

st.set_page_config(page_title="AI Anomaly Detection | TX-MGT-01", layout="wide")
apply_enterprise_theme()
data = render_sidebar_controls()

scored_df = data["scored_df"]
cell_df = data["cell_anomalies"]

st.title("AI Anomaly Detection")
st.caption("Low-Rank Poisson Matrix Modelling & Entrywise Poisson Deviance Residual Scoring")

# Sidebar / Top Filters
with st.expander("Filters (Store, Product, Category, Date Range, Risk Level)", expanded=True):
    f1, f2, f3, f4 = st.columns(4)
    stores_opt = ["All"] + sorted(scored_df["store_name"].unique().tolist())
    cats_opt = ["All"] + sorted(scored_df["category"].unique().tolist())
    sel_store = f1.selectbox("Store", stores_opt)
    sel_cat = f2.selectbox("Category", cats_opt)

    if sel_cat != "All":
        prod_candidates = sorted(scored_df.loc[scored_df["category"] == sel_cat, "product_name"].unique().tolist())
    else:
        prod_candidates = sorted(scored_df["product_name"].unique().tolist())
    sel_prod = f3.selectbox("Product", ["All"] + prod_candidates)

    default_risks = ["Low Risk", "Medium Risk", "High Risk", "Critical Risk"]
    sel_risks = f4.multiselect("Risk Level", SEVERITY_ORDER, default=default_risks)

    min_d = scored_df["date"].min().date()
    max_d = scored_df["date"].max().date()
    date_range = st.date_input("Date Range", value=(min_d, max_d), min_value=min_d, max_value=max_d)

# Apply filters to record-level and Store-SKU matrix views
rec_filt = scored_df.copy()
cell_filt = cell_df.copy()

if sel_store != "All":
    rec_filt = rec_filt[rec_filt["store_name"] == sel_store]
    cell_filt = cell_filt[cell_filt["store_name"] == sel_store]
if sel_cat != "All":
    rec_filt = rec_filt[rec_filt["category"] == sel_cat]
    cell_filt = cell_filt[cell_filt["category"] == sel_cat]
if sel_prod != "All":
    rec_filt = rec_filt[rec_filt["product_name"] == sel_prod]
    cell_filt = cell_filt[cell_filt["product_name"] == sel_prod]
if sel_risks:
    rec_filt = rec_filt[rec_filt["anomaly_severity"].isin(sel_risks)]
    cell_filt = cell_filt[cell_filt["anomaly_severity"].isin(sel_risks)]

if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
    start_d, end_d = date_range
    rec_filt = rec_filt[(rec_filt["date"].dt.date >= start_d) & (rec_filt["date"].dt.date <= end_d)]

k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card("Filtered Records", f"{len(rec_filt):,}", "Matching selected filters")
with k2:
    render_kpi_card("Critical + High Records", f"{int(rec_filt['anomaly_severity'].isin(['Critical Risk', 'High Risk']).sum()):,}", "Elevated Poisson deviance tail")
with k3:
    render_kpi_card("Filtered Est. Loss", f"${rec_filt['estimated_financial_loss'].sum():,.2f}", "Positive missing stock exposure")
with k4:
    render_kpi_card("Flagged Store-SKU Cells", f"{len(cell_filt):,}", "Cross-sectional matrix combinations")

col_left, col_right = st.columns(2)
with col_left:
    fig_cell = px.scatter(
        cell_df,
        x="expected_count",
        y="observed_count",
        color="anomaly_severity",
        color_discrete_map=RISK_COLORS,
        category_orders={"anomaly_severity": SEVERITY_ORDER},
        hover_data=["store_id", "product_id", "product_name", "poisson_deviance_residual", "estimated_financial_loss"],
        title="Cross-Sectional Store × SKU Matrix: Expected vs. Observed Discrepancy Counts",
        labels={"expected_count": "Low-Rank Poisson Expected Count", "observed_count": "Observed Missing Units"},
    )
    max_axis = max(float(cell_df["expected_count"].max()), float(cell_df["observed_count"].max()))
    fig_cell.add_shape(type="line", x0=0, y0=0, x1=max_axis, y1=max_axis, line=dict(dash="dash", color="#475569"))
    st.plotly_chart(style_plotly(fig_cell), use_container_width=True)

with col_right:
    sample_rec = rec_filt.sort_values("anomaly_score", ascending=False).head(1500)
    if not sample_rec.empty:
        fig_rec = px.scatter(
            sample_rec,
            x="expected_count",
            y="observed_count",
            color="anomaly_severity",
            color_discrete_map=RISK_COLORS,
            category_orders={"anomaly_severity": SEVERITY_ORDER},
            hover_data=["transaction_id", "date", "store_id", "product_name", "poisson_deviance_residual", "attributed_cause"],
            title="Top Filtered Daily Records: Expected vs. Observed Count",
            labels={"expected_count": "Expected Daily Poisson Rate", "observed_count": "Observed Discrepancy Count"},
        )
        st.plotly_chart(style_plotly(fig_rec), use_container_width=True)
    else:
        st.info("No records match the current filter selection.")

st.subheader("Cross-Sectional Store × SKU Matrix Anomalies")
st.dataframe(
    cell_filt[[
        "store_id", "store_name", "product_id", "product_name", "category",
        "observed_count", "expected_count", "prediction_difference",
        "poisson_deviance_residual", "anomaly_score", "anomaly_severity",
        "estimated_financial_loss",
    ]].head(200),
    use_container_width=True,
    hide_index=True,
)

st.subheader("Record-Level Detected Anomalies")
display_cols = [
    "transaction_id", "date", "store_id", "store_name", "product_id",
    "product_name", "category", "shift_name", "observed_count",
    "expected_count", "prediction_difference", "poisson_deviance_residual",
    "anomaly_score", "anomaly_severity", "estimated_financial_loss",
    "attributed_cause",
]
rec_sorted = rec_filt.sort_values(["anomaly_score", "estimated_financial_loss"], ascending=[False, False])
st.dataframe(rec_sorted[display_cols].head(500), use_container_width=True, hide_index=True)

csv_bytes = rec_sorted[display_cols].to_csv(index=False).encode("utf-8")
st.download_button(
    label="Download Filtered Anomaly Report (CSV)",
    data=csv_bytes,
    file_name="tx_mgt_01_anomaly_report.csv",
    mime="text/csv",
)
