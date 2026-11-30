"""
Page 6: Recommendations — Data-Backed Loss Prevention Action Plan.
"""

from __future__ import annotations

import streamlit as st

from src.ui_helpers import apply_enterprise_theme, render_kpi_card, render_sidebar_controls

st.set_page_config(page_title="Recommendations | TX-MGT-01", layout="wide")
apply_enterprise_theme()
data = render_sidebar_controls()

rec_df = data["recommendations"]

st.title("Actionable Loss-Prevention Recommendations")
st.caption("Prioritized operational interventions supported by detected Poisson anomalies and attribution evidence")

sel_priorities = st.multiselect(
    "Filter by Priority",
    options=["Critical", "High", "Medium", "Low"],
    default=["Critical", "High", "Medium", "Low"],
)
filt_recs = rec_df[rec_df["priority"].isin(sel_priorities)] if sel_priorities else rec_df

k1, k2, k3 = st.columns(3)
with k1:
    render_kpi_card("Total Action Items", f"{len(filt_recs)}", "Generated from live model evidence")
with k2:
    render_kpi_card("Critical & High Actions", f"{int(filt_recs['priority'].isin(['Critical', 'High']).sum())}", "Immediate audit & control targets")
with k3:
    render_kpi_card("Targeted Exposure", f"${filt_recs['estimated_exposure'].sum():,.2f}", "Combined financial exposure across items")

st.markdown("---")

for _, row in filt_recs.iterrows():
    prio = row["priority"]
    st.markdown(
        f"""
        <div class="rec-card">
            <span class="badge badge-{prio}">{prio.upper()}</span>
            &nbsp;&nbsp;<strong>{row['focus_area']}</strong> — <code>{row['target']}</code>
            <span style="float:right; font-weight:700; color:#0f172a;">Exposure: ${row['estimated_exposure']:,.2f}</span>
            <p style="margin:8px 0 4px 0; color:#334155;"><strong>Evidence:</strong> {row['supporting_evidence']}</p>
            <p style="margin:0; color:#0f4c81;"><strong>Recommended Action:</strong> {row['recommended_action']}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.subheader("Structured Action Plan Table")
st.dataframe(filt_recs, use_container_width=True, hide_index=True)

csv_bytes = filt_recs.to_csv(index=False).encode("utf-8")
st.download_button(
    label="Download Loss-Prevention Action Plan (CSV)",
    data=csv_bytes,
    file_name="tx_mgt_01_recommendations.csv",
    mime="text/csv",
)
