"""
Shared UI Helpers, Caching, and Enterprise Styling for Streamlit Dashboard.
"""

from __future__ import annotations

from typing import Dict

import plotly.graph_objects as go
import streamlit as st

from src.config import DEFAULT_RISK_THRESHOLDS, ISOLATION_FOREST_CONFIG, POISSON_MODEL_CONFIG
from src.pipeline import run_full_pipeline

RISK_COLORS: Dict[str, str] = {
    "Normal": "#64748b",
    "Low Risk": "#0284c7",
    "Medium Risk": "#d97706",
    "High Risk": "#ea580c",
    "Critical Risk": "#dc2626",
}

CAUSE_COLORS: Dict[str, str] = {
    "Spoilage / Expiry": "#d97706",
    "Unexplained Discrepancy": "#dc2626",
    "Stock Recording Error": "#7c3aed",
    "Mislabeling": "#0284c7",
    "Unknown": "#475569",
    "Normal Variation": "#94a3b8",
}


def apply_enterprise_theme() -> None:
    """Apply clean enterprise analytics CSS styling."""
    st.markdown(
        """
        <style>
        .main .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2.5rem;
            max-width: 1440px;
        }
        .kpi-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 14px 14px;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
            margin-bottom: 10px;
            min-height: 112px;
        }
        .kpi-label {
            font-size: 0.72rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.03em;
            color: #64748b;
            margin-bottom: 6px;
        }
        .kpi-value {
            font-size: 1.32rem;
            font-weight: 700;
            color: #0f172a;
            line-height: 1.2;
            white-space: nowrap;
        }
        .kpi-sub {
            font-size: 0.78rem;
            color: #475569;
            margin-top: 4px;
        }
        .section-banner {
            background: #f8fafc;
            border-left: 4px solid #0f4c81;
            padding: 10px 14px;
            border-radius: 6px;
            margin: 8px 0 16px 0;
            font-size: 0.92rem;
            color: #1e293b;
        }
        .ethics-note {
            background: #fffbeb;
            border-left: 4px solid #d97706;
            padding: 10px 14px;
            border-radius: 6px;
            margin: 8px 0 16px 0;
            font-size: 0.88rem;
            color: #78350f;
        }
        .rec-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 16px 18px;
            margin-bottom: 12px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }
        .badge {
            display: inline-block;
            padding: 2px 9px;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 700;
            color: #ffffff;
        }
        .badge-Critical { background: #dc2626; }
        .badge-High { background: #ea580c; }
        .badge-Medium { background: #d97706; }
        .badge-Low { background: #0284c7; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtitle: str = "") -> None:
    """Render a clean metric card."""
    sub_html = f'<div class="kpi-sub">{subtitle}</div>' if subtitle else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_plotly(fig: go.Figure, height: int = 380) -> go.Figure:
    """Apply consistent enterprise Plotly layout defaults."""
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=24, r=24, t=44, b=32),
        font=dict(family="Inter, Segoe UI, sans-serif", size=12, color="#1e293b"),
        title_font=dict(size=15, color="#0f172a"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    return fig


@st.cache_resource(show_spinner="Running Low-Rank Poisson & Loss Attribution Pipeline...")
def load_cached_pipeline(
    rank: int = POISSON_MODEL_CONFIG["rank"],
    l2_reg: float = POISSON_MODEL_CONFIG["l2_reg"],
    low_thr: float = DEFAULT_RISK_THRESHOLDS["low"],
    med_thr: float = DEFAULT_RISK_THRESHOLDS["medium"],
    high_thr: float = DEFAULT_RISK_THRESHOLDS["high"],
    crit_thr: float = DEFAULT_RISK_THRESHOLDS["critical"],
    contamination: float = ISOLATION_FOREST_CONFIG["contamination"],
) -> Dict[str, object]:
    """Run and cache the full analytical pipeline for Streamlit pages."""
    thresholds = {
        "low": low_thr,
        "medium": med_thr,
        "high": high_thr,
        "critical": crit_thr,
    }
    return run_full_pipeline(
        thresholds=thresholds,
        rank=rank,
        l2_reg=l2_reg,
        contamination=contamination,
        persist_db=False,
        save_artifacts=True,
    )


def render_sidebar_controls() -> Dict[str, object]:
    """Render shared sidebar model threshold controls and return pipeline outputs."""
    st.sidebar.markdown("### Project TX-MGT-01")
    st.sidebar.caption("Retail Shrinkage Detection & Loss Attribution")

    with st.sidebar.expander("Model & Threshold Settings", expanded=False):
        rank = st.slider("Poisson Matrix Rank (r)", min_value=1, max_value=6, value=POISSON_MODEL_CONFIG["rank"])
        l2_reg = st.select_slider("L2 Regularization", options=[0.01, 0.05, 0.1, 0.25], value=POISSON_MODEL_CONFIG["l2_reg"])
        med_thr = st.slider("Detection Cutoff (Medium Risk Z)", min_value=1.5, max_value=3.5, value=DEFAULT_RISK_THRESHOLDS["medium"], step=0.05)
        high_thr = st.slider("High Risk Z", min_value=2.5, max_value=4.5, value=DEFAULT_RISK_THRESHOLDS["high"], step=0.05)
        crit_thr = st.slider("Critical Risk Z", min_value=3.2, max_value=5.5, value=DEFAULT_RISK_THRESHOLDS["critical"], step=0.05)
        contamination = st.slider("IForest Contamination", min_value=0.01, max_value=0.12, value=ISOLATION_FOREST_CONFIG["contamination"], step=0.01)

    low_thr = min(DEFAULT_RISK_THRESHOLDS["low"], med_thr - 0.1)

    data = load_cached_pipeline(
        rank=rank,
        l2_reg=l2_reg,
        low_thr=low_thr,
        med_thr=med_thr,
        high_thr=high_thr,
        crit_thr=crit_thr,
        contamination=contamination,
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown(f"**Data Source:** `{data['data_source']}`")
    fit_sum = data["poisson_detector"].pos_model.fit_summary_
    st.sidebar.markdown(
        f"**Matrix:** {fit_sum.n_stores} Stores × {fit_sum.n_skus} SKUs  \n"
        f"**Converged:** `{fit_sum.converged}` ({fit_sum.n_iter} iter)"
    )
    return data
