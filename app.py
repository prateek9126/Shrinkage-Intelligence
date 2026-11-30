"""
Project TX-MGT-01: AI-Powered Retail Inventory Shrinkage Detection & Loss Attribution System.
Streamlit Main Application Entrypoint.
"""

from __future__ import annotations

import streamlit as st

from src.ui_helpers import apply_enterprise_theme, render_kpi_card, render_sidebar_controls

st.set_page_config(
    page_title="TX-MGT-01 | Retail Shrinkage Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_enterprise_theme()
data = render_sidebar_controls()

scored_df = data["scored_df"]
cell_df = data["cell_anomalies"]
attr = data["attribution"]
fit_sum = data["poisson_detector"].pos_model.fit_summary_

st.title("AI-Powered Retail Inventory Shrinkage Detection & Loss Attribution")
st.caption("Project ID: TX-MGT-01 | Inspired by Farias, Li, & Peng (MSOM 2024, DOI: 10.1287/msom.2023.0146)")

st.markdown(
    """
    <div class="section-banner">
    This decision-support platform models cross-sectional <strong>Store × SKU</strong> inventory discrepancy patterns
    using a strictly positive <strong>Low-Rank Poisson Matrix Model</strong>, flags statistically unusual deviations via
    <strong>Poisson Deviance Residuals &amp; Exact Tail Scores</strong>, attributes financial exposure across operational
    signals, and benchmarks against an <strong>Isolation Forest</strong> baseline.
    </div>
    """,
    unsafe_allow_html=True,
)

c1, c2, c3, c4 = st.columns(4)
with c1:
    render_kpi_card("Observation Window", f"{data['validation_report']['date_range'][0]} → {data['validation_report']['date_range'][1]}", "180 daily inventory snapshots")
with c2:
    render_kpi_card("Dataset Coverage", f"{len(scored_df):,} records", f"{fit_sum.n_stores} Stores × {fit_sum.n_skus} SKUs")
with c3:
    render_kpi_card("Estimated Shrinkage Loss", f"${scored_df['estimated_financial_loss'].sum():,.2f}", f"Surplus overage tracked separately: ${scored_df['surplus_value'].sum():,.2f}")
with c4:
    crit_cells = int((cell_df["anomaly_severity"] == "Critical Risk").sum())
    render_kpi_card("Poisson Matrix Hotspots", f"{crit_cells} Critical Cells", f"Min λ={fit_sum.min_expected_rate:.2f} | Max λ={fit_sum.max_expected_rate:.2f}")

st.markdown("### Platform Modules")
col_a, col_b = st.columns(2)
with col_a:
    st.markdown(
        """
        - **1. Executive Overview** — Chain-wide KPIs, monthly loss trends, store & category comparisons, and discrepancy distributions.
        - **2. AI Anomaly Detection** — Store × SKU expected vs. observed counts, Poisson deviance residuals, severity filters, and CSV export.
        - **3. Loss Attribution** — Store, SKU, category, time-window, shift-timing, and operational cause evidence with Store × Category loss heatmap.
        """
    )
with col_b:
    st.markdown(
        """
        - **4. High-Risk Inventory** — Frequently affected SKUs, expiring perishable exposure, and abnormal stock adjustment movements.
        - **5. Model Performance** — Low-Rank Poisson vs. Isolation Forest vs. Rule-Based benchmark on synthetic prototype labels.
        - **6. Recommendations** — Prioritized, data-backed loss-prevention actions ready for retail operations teams.
        """
    )

st.info("Use the sidebar navigation on the left to explore each analytical page, or expand **Model & Threshold Settings** to tune detection sensitivity interactively.")
