"""
Page 3: Loss Attribution — Store, Product, Category, Time-Window, Shift, and Cause Evidence.
"""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from src.ui_helpers import CAUSE_COLORS, apply_enterprise_theme, render_sidebar_controls, style_plotly

st.set_page_config(page_title="Loss Attribution | TX-MGT-01", layout="wide")
apply_enterprise_theme()
data = render_sidebar_controls()

attr = data["attribution"]
store_attr = attr["store_attribution"]
prod_attr = attr["product_attribution"]
cat_attr = attr["category_attribution"]
shift_attr = attr["shift_attribution"]
time_daily = attr["time_attribution"]["daily"]
time_weekly = attr["time_attribution"]["weekly"]
heatmap_df = attr["store_category_heatmap"]
cause_summary = attr["cause_summary"]
attributed_df = attr["attributed_df"]

st.title("Inventory Loss Attribution")
st.caption("Where, when, and why inventory discrepancies occur across stores, SKUs, categories, shifts, and operational signals")

# Store x Category Interactive Heatmap
st.subheader("Interactive Store × Category Estimated Loss Heatmap ($)")
fig_heat = px.imshow(
    heatmap_df,
    text_auto=",.0f",
    aspect="auto",
    color_continuous_scale="YlOrRd",
    labels=dict(x="Product Category", y="Retail Store", color="Est. Loss ($)"),
    title="Estimated Inventory Loss ($) by Store and Product Category",
)
fig_heat.update_xaxes(tickangle=-25)
st.plotly_chart(style_plotly(fig_heat, height=460), use_container_width=True)

tab_store, tab_prod, tab_cat, tab_time, tab_shift, tab_cause = st.tabs(
    ["Store Ranking", "Product Ranking", "Category Analysis", "Time-Window Analysis", "Shift Analysis", "Cause & Evidence"]
)

with tab_store:
    st.subheader("Store-Wise Shrinkage & Loss Ranking")
    fig_s = px.bar(
        store_attr,
        x="store_name",
        y="shrinkage_pct",
        color="estimated_financial_loss",
        color_continuous_scale="OrRd",
        title="Stores Ranked by Shrinkage Percentage (%)",
        labels={"store_name": "Store", "shrinkage_pct": "Shrinkage %", "estimated_financial_loss": "Loss ($)"},
    )
    fig_s.update_xaxes(tickangle=-25)
    st.plotly_chart(style_plotly(fig_s), use_container_width=True)
    st.dataframe(
        store_attr[[
            "store_id", "store_name", "location", "shrinkage_pct",
            "positive_discrepancy_units", "negative_discrepancy_units",
            "estimated_financial_loss", "surplus_value", "detected_anomalies", "anomaly_rate_pct",
        ]],
        use_container_width=True,
        hide_index=True,
    )

with tab_prod:
    st.subheader("Top 20 High-Loss SKUs")
    top_prods = prod_attr.head(20)
    fig_p = px.bar(
        top_prods.sort_values("estimated_financial_loss", ascending=True),
        x="estimated_financial_loss",
        y="product_name",
        orientation="h",
        color="category",
        title="Top 20 Products by Estimated Financial Loss ($)",
        labels={"estimated_financial_loss": "Estimated Loss ($)", "product_name": "Product"},
    )
    st.plotly_chart(style_plotly(fig_p, height=500), use_container_width=True)
    st.dataframe(prod_attr.head(50), use_container_width=True, hide_index=True)

with tab_cat:
    st.subheader("Category-Wise Shrinkage Comparison")
    c1, c2 = st.columns(2)
    with c1:
        fig_c1 = px.pie(
            cat_attr,
            names="category",
            values="estimated_financial_loss",
            hole=0.42,
            title="Share of Total Estimated Shrinkage Loss ($)",
        )
        st.plotly_chart(style_plotly(fig_c1), use_container_width=True)
    with c2:
        fig_c2 = px.bar(
            cat_attr.sort_values("shrinkage_pct", ascending=False),
            x="category",
            y="shrinkage_pct",
            color="detected_anomalies",
            title="Shrinkage Rate (%) & Anomaly Volume by Category",
        )
        fig_c2.update_xaxes(tickangle=-25)
        st.plotly_chart(style_plotly(fig_c2), use_container_width=True)
    st.dataframe(cat_attr, use_container_width=True, hide_index=True)

with tab_time:
    st.subheader("Daily & Weekly Discrepancy Trends and Unusual Time Windows")
    fig_t = px.line(
        time_daily,
        x="date",
        y="estimated_financial_loss",
        title="Daily Estimated Loss ($) with Unusual Time Windows Highlighted (Z ≥ 2.0)",
        labels={"date": "Date", "estimated_financial_loss": "Daily Loss ($)"},
    )
    unusual = time_daily[time_daily["is_unusual_window"]]
    if not unusual.empty:
        fig_t.add_scatter(
            x=unusual["date"],
            y=unusual["estimated_financial_loss"],
            mode="markers",
            name="Unusual Window (Z ≥ 2.0)",
            marker=dict(color="#dc2626", size=9, symbol="diamond"),
        )
    st.plotly_chart(style_plotly(fig_t), use_container_width=True)

    fig_w = px.bar(
        time_weekly,
        x="year_week",
        y="detected_anomalies",
        color="estimated_financial_loss",
        title="Weekly Detected Anomalies & Financial Loss",
        labels={"year_week": "ISO Week", "detected_anomalies": "Detected Anomalies"},
    )
    fig_w.update_xaxes(tickangle=-35)
    st.plotly_chart(style_plotly(fig_w), use_container_width=True)

with tab_shift:
    st.subheader("Shift-Wise Operational Discrepancy Analysis")
    st.markdown(
        """
        <div class="ethics-note">
        <strong>Governance Notice:</strong> Shift-level discrepancy metrics reflect operational timing
        (receiving deliveries, overnight restocking, or closing cycle counts). Shift-level correlation
        is <strong>not</strong> evidence of misconduct by any individual employee.
        </div>
        """,
        unsafe_allow_html=True,
    )
    c1, c2 = st.columns(2)
    with c1:
        fig_sh1 = px.bar(
            shift_attr,
            x="shift_name",
            y="unexplained_rate_pct",
            color="shift_name",
            title="Unexplained Discrepancy Rate (%) by Shift",
            labels={"shift_name": "Shift", "unexplained_rate_pct": "Unexplained Rate (%)"},
        )
        st.plotly_chart(style_plotly(fig_sh1), use_container_width=True)
    with c2:
        fig_sh2 = px.bar(
            shift_attr,
            x="shift_name",
            y="estimated_financial_loss",
            color="anomaly_rate_pct",
            title="Estimated Financial Loss ($) by Shift",
            labels={"shift_name": "Shift", "estimated_financial_loss": "Estimated Loss ($)"},
        )
        st.plotly_chart(style_plotly(fig_sh2), use_container_width=True)
    st.dataframe(shift_attr, use_container_width=True, hide_index=True)

with tab_cause:
    st.subheader("Potential Cause Attribution & Operational Evidence")
    fig_cause = px.bar(
        cause_summary[cause_summary["attributed_cause"] != "Normal Variation"],
        x="attributed_cause",
        y="estimated_financial_loss",
        color="attributed_cause",
        color_discrete_map=CAUSE_COLORS,
        title="Estimated Financial Loss by Attributed Operational Cause (Excluding Normal Variation)",
        labels={"attributed_cause": "Attributed Cause", "estimated_financial_loss": "Estimated Loss ($)"},
    )
    st.plotly_chart(style_plotly(fig_cause), use_container_width=True)
    st.dataframe(cause_summary, use_container_width=True, hide_index=True)

    st.markdown("#### Sample Attributed Anomaly Evidence")
    ev_sample = (
        attributed_df[attributed_df["is_anomaly_pred"] == 1]
        .sort_values("anomaly_score", ascending=False)
        .head(100)
    )
    st.dataframe(
        ev_sample[[
            "transaction_id", "date", "store_id", "product_name",
            "inventory_discrepancy", "estimated_financial_loss",
            "attributed_cause", "attribution_evidence",
        ]],
        use_container_width=True,
        hide_index=True,
    )
