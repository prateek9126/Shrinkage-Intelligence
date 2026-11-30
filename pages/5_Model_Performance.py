"""
Page 5: Model Performance — Low-Rank Poisson vs. Isolation Forest vs. Rule-Based Benchmark.
"""

from __future__ import annotations

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import roc_curve

from src.ui_helpers import apply_enterprise_theme, render_kpi_card, render_sidebar_controls, style_plotly

st.set_page_config(page_title="Model Performance | TX-MGT-01", layout="wide")
apply_enterprise_theme()
data = render_sidebar_controls()

scored_df = data["scored_df"]
eval_res = data["evaluation"]

st.title("Model Performance & Benchmark Comparison")
st.caption("Evaluation of Low-Rank Poisson Anomaly Detection against Isolation Forest and Rule-Based Baselines")

st.markdown(
    """
    <div class="ethics-note">
    <strong>Prototype Evaluation Notice:</strong> Metrics on this page are measured against synthetic ground-truth
    labels (<code>is_anomaly_gt</code>, <code>scenario_label</code>) generated for controlled testing. They illustrate
    comparative model behavior under simulated scenarios and are <strong>not</strong> real-world production accuracy.
    </div>
    """,
    unsafe_allow_html=True,
)

if eval_res is None:
    st.warning("Synthetic ground-truth labels (`is_anomaly_gt`) are not present in the loaded dataset.")
    st.stop()

comp_df = eval_res["comparison"]
scen_df = eval_res["scenario_breakdown"]

pois_row = comp_df[comp_df["model"] == "Low-Rank Poisson"].iloc[0]
if_row = comp_df[comp_df["model"] == "Isolation Forest"].iloc[0]

k1, k2, k3, k4, k5 = st.columns(5)
with k1:
    render_kpi_card("Poisson Precision", f"{pois_row['precision']:.2%}", f"IForest: {if_row['precision']:.2%}")
with k2:
    render_kpi_card("Poisson Recall", f"{pois_row['recall']:.2%}", f"IForest: {if_row['recall']:.2%}")
with k3:
    render_kpi_card("Poisson F1-Score", f"{pois_row['f1_score']:.2%}", f"IForest: {if_row['f1_score']:.2%}")
with k4:
    render_kpi_card("Poisson False Pos. Rate", f"{pois_row['false_positive_rate']:.3%}", f"IForest: {if_row['false_positive_rate']:.3%}")
with k5:
    render_kpi_card("Poisson ROC-AUC", f"{pois_row['roc_auc']:.4f}", f"Loss captured: {pois_row['loss_capture_pct']:.1f}%")

st.subheader("Comparative Metrics Table")
st.dataframe(comp_df, use_container_width=True, hide_index=True)

c1, c2 = st.columns(2)
with c1:
    melt_df = comp_df.melt(
        id_vars="model",
        value_vars=["precision", "recall", "f1_score", "roc_auc"],
        var_name="Metric",
        value_name="Score",
    )
    fig_bar = px.bar(
        melt_df,
        x="Metric",
        y="Score",
        color="model",
        barmode="group",
        title="Model Comparison: Precision, Recall, F1-Score & ROC-AUC",
    )
    fig_bar.update_yaxes(range=[0, 1.05])
    st.plotly_chart(style_plotly(fig_bar), use_container_width=True)

with c2:
    # Compute ROC curves on sampled or full scores
    y_true = scored_df["is_anomaly_gt"].to_numpy(dtype=int)
    fig_roc = go.Figure()
    for name, col, color in [
        ("Low-Rank Poisson", "anomaly_score", "#0f4c81"),
        ("Isolation Forest", "iforest_score", "#ea580c"),
        ("Rule-Based Threshold", "rule_score", "#475569"),
    ]:
        fpr, tpr, _ = roc_curve(y_true, scored_df[col].to_numpy(dtype=float))
        # Downsample curve points cleanly for fast interactive rendering
        if len(fpr) > 400:
            idx = np.linspace(0, len(fpr) - 1, 400, dtype=int)
            fpr, tpr = fpr[idx], tpr[idx]
        fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=name, line=dict(color=color, width=2.5)))
    fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random Baseline", line=dict(dash="dash", color="#94a3b8")))
    fig_roc.update_layout(
        title="ROC Curve Comparison",
        xaxis_title="False Positive Rate (1 - Specificity)",
        yaxis_title="True Positive Rate (Recall)",
    )
    st.plotly_chart(style_plotly(fig_roc), use_container_width=True)

st.subheader("Confusion Matrices (Low-Rank Poisson vs. Isolation Forest)")
cm1, cm2 = st.columns(2)
for col_ui, row, title in [
    (cm1, pois_row, "Low-Rank Poisson Confusion Matrix"),
    (cm2, if_row, "Isolation Forest Confusion Matrix"),
]:
    cm_vals = [[int(row["true_negatives"]), int(row["false_positives"])], [int(row["false_negatives"]), int(row["true_positives"])]]
    fig_cm = px.imshow(
        cm_vals,
        x=["Predicted Normal", "Predicted Anomaly"],
        y=["Actual Normal", "Actual Anomaly"],
        text_auto=",",
        color_continuous_scale="Blues",
        title=title,
    )
    col_ui.plotly_chart(style_plotly(fig_cm, height=340), use_container_width=True)

st.subheader("Detection Rate by Operational Scenario")
st.dataframe(scen_df, use_container_width=True, hide_index=True)

with st.expander("Metric Guide for Retail Operations Managers (Plain-English Definitions)", expanded=True):
    st.markdown(
        """
        - **Precision:** Out of all alerts flagged by the model, what percentage were genuine operational anomalies? High precision prevents audit fatigue for store teams.
        - **Recall (Sensitivity):** Out of all true shrinkage/error events, what percentage did the model catch? High recall minimizes undetected financial leakage.
        - **F1-Score:** The harmonic balance between Precision and Recall (1.00 = perfect).
        - **False-Positive Rate (FPR):** Percentage of normal inventory days mistakenly flagged as anomalies (e.g., notice Isolation Forest flags ~19% of sudden demand spikes, whereas Low-Rank Poisson flags <0.5%).
        - **ROC-AUC:** Measures how reliably the continuous anomaly score ranks true anomalies above normal records across all possible cutoff thresholds.
        - **Why Models Differ:** Static ERP rules work well when single-day shocks exceed fixed unit cutoffs, but struggle when high-velocity produce naturally fluctuates ±3 units or slow-moving cosmetics lose 2 units/day. Isolation Forest looks globally at tabular features and mistakes normal promotional demand surges for anomalies. The **Low-Rank Poisson** model learns each Store × SKU's baseline rate, keeping false alarms low during demand surges while pinpointing Store × SKU deviations.
        """
    )
