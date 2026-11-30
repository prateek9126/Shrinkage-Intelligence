"""
Integration tests for Phase 4, 5, and 6: Baselines, Loss Attribution,
Recommendations, and End-to-End Pipeline with CSV fallback.
"""

from __future__ import annotations

from pathlib import Path

from src.data_generation import generate_retail_inventory_dataset
from src.database import DatabaseManager
from src.pipeline import run_full_pipeline


def test_end_to_end_pipeline_and_csv_fallback(tmp_path: Path):
    csv_file = tmp_path / "test_retail.csv"
    generate_retail_inventory_dataset(num_days=20, seed=11, output_path=csv_file)

    res = run_full_pipeline(
        csv_path=csv_file,
        persist_db=False,
        save_artifacts=False,
    )

    scored = res["scored_df"]
    cells = res["cell_anomalies"]
    attr = res["attribution"]
    recs = res["recommendations"]
    eval_res = res["evaluation"]

    assert len(scored) == 12 * 100 * 20
    assert len(cells) == 12 * 100
    assert "attributed_cause" in scored.columns
    assert "attribution_evidence" in scored.columns
    assert set(attr["store_attribution"].columns) >= {"store_id", "shrinkage_pct", "estimated_financial_loss"}
    assert len(recs) >= 5
    assert eval_res is not None
    assert len(eval_res["comparison"]) == 3

    # Verify DatabaseManager CSV fallback works gracefully when DB port is closed
    db = DatabaseManager(
        db_config={"host": "127.0.0.1", "port": 59999, "dbname": "none", "user": "none", "password": "none"},
        csv_fallback_path=csv_file,
    )
    loaded_df, source = db.load_raw_inventory()
    assert source == "csv_fallback"
    assert len(loaded_df) == len(scored)
