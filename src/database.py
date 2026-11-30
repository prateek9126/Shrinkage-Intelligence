"""
Phase 6: PostgreSQL Integration with Graceful CSV Fallback.

Manages PostgreSQL schema initialization, bulk persistence across all 8
normalized tables, analytical reads, and automatic CSV fallback when
PostgreSQL is not reachable or credentials are not configured.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import pandas as pd
import psycopg2
from psycopg2.extras import execute_values

from src.config import DATABASE_DIR, DB_CONFIG, DEFAULT_DATASET_PATH, REPORTS_DIR


class DatabaseManager:
    """PostgreSQL persistence layer with automatic CSV fallback."""

    def __init__(
        self,
        db_config: Optional[Dict[str, object]] = None,
        schema_path: Path | str = DATABASE_DIR / "schema.sql",
        csv_fallback_path: Path | str = DEFAULT_DATASET_PATH,
    ) -> None:
        self.db_config = dict(db_config or DB_CONFIG)
        self.schema_path = Path(schema_path)
        self.csv_fallback_path = Path(csv_fallback_path)

    def _connect(self):
        return psycopg2.connect(
            host=self.db_config["host"],
            port=self.db_config["port"],
            dbname=self.db_config["dbname"],
            user=self.db_config["user"],
            password=self.db_config["password"],
            connect_timeout=3,
        )

    def is_postgres_available(self) -> Tuple[bool, str]:
        """Check whether PostgreSQL is reachable using configured credentials."""
        try:
            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT 1;")
            return True, "Connected to PostgreSQL"
        except Exception as exc:
            return False, f"PostgreSQL unavailable ({exc}); using CSV fallback"

    def initialize_schema(self) -> bool:
        """Create tables and indexes defined in database/schema.sql."""
        if not self.schema_path.exists():
            raise FileNotFoundError(f"Schema file not found: {self.schema_path}")
        sql = self.schema_path.read_text(encoding="utf-8")
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(sql)
            conn.commit()
        return True

    def persist_pipeline_outputs(
        self,
        scored_df: pd.DataFrame,
        batch_size: int = 5000,
    ) -> Dict[str, object]:
        """
        Persist pipeline outputs into all 8 PostgreSQL tables if available;
        otherwise write structured CSV fallback snapshots to reports/.
        """
        available, msg = self.is_postgres_available()
        if not available:
            fallback_dir = REPORTS_DIR / "csv_db_fallback"
            fallback_dir.mkdir(parents=True, exist_ok=True)
            scored_out = fallback_dir / "scored_inventory_snapshot.csv"
            scored_df.to_csv(scored_out, index=False)
            return {
                "backend": "csv_fallback",
                "status": msg,
                "rows_persisted": len(scored_df),
                "fallback_file": str(scored_out),
            }

        self.initialize_schema()

        with self._connect() as conn:
            with conn.cursor() as cur:
                # Clear transactional tables for clean idempotent reload
                cur.execute(
                    """
                    TRUNCATE TABLE
                        loss_attribution,
                        anomaly_results,
                        stock_adjustments,
                        sales_transactions,
                        inventory_records
                    RESTART IDENTITY CASCADE;
                    """
                )

                # 1. stores
                stores = scored_df[["store_id", "store_name", "location"]].drop_duplicates("store_id")
                execute_values(
                    cur,
                    """
                    INSERT INTO stores (store_id, store_name, location)
                    VALUES %s
                    ON CONFLICT (store_id) DO UPDATE SET
                        store_name = EXCLUDED.store_name,
                        location = EXCLUDED.location;
                    """,
                    list(stores.itertuples(index=False, name=None)),
                )

                # 2. products
                prods = scored_df[["product_id", "product_name", "category", "unit_cost", "selling_price", "supplier_id"]].drop_duplicates("product_id")
                execute_values(
                    cur,
                    """
                    INSERT INTO products (product_id, product_name, category, unit_cost, selling_price, supplier_id)
                    VALUES %s
                    ON CONFLICT (product_id) DO UPDATE SET
                        product_name = EXCLUDED.product_name,
                        category = EXCLUDED.category,
                        unit_cost = EXCLUDED.unit_cost,
                        selling_price = EXCLUDED.selling_price,
                        supplier_id = EXCLUDED.supplier_id;
                    """,
                    list(prods.itertuples(index=False, name=None)),
                )

                # 3. employee_shifts
                shifts = scored_df[["shift_id", "shift_name"]].drop_duplicates("shift_id")
                execute_values(
                    cur,
                    """
                    INSERT INTO employee_shifts (shift_id, shift_name)
                    VALUES %s
                    ON CONFLICT (shift_id) DO UPDATE SET
                        shift_name = EXCLUDED.shift_name;
                    """,
                    list(shifts.itertuples(index=False, name=None)),
                )

                # Format dates cleanly
                work = scored_df.copy()
                work["record_date"] = pd.to_datetime(work["date"]).dt.date
                work["exp_date"] = pd.to_datetime(work["expiry_date"]).dt.date

                # 4. inventory_records
                inv_cols = [
                    "transaction_id", "record_date", "store_id", "product_id", "shift_id",
                    "opening_stock", "stock_received", "expected_closing_stock",
                    "physical_closing_stock", "exp_date", "damaged_quantity",
                    "returned_quantity", "inventory_discrepancy",
                    "estimated_financial_loss", "surplus_value",
                ]
                execute_values(
                    cur,
                    """
                    INSERT INTO inventory_records (
                        transaction_id, record_date, store_id, product_id, shift_id,
                        opening_stock, stock_received, expected_closing_stock,
                        physical_closing_stock, expiry_date, damaged_quantity,
                        returned_quantity, inventory_discrepancy,
                        estimated_financial_loss, surplus_value
                    ) VALUES %s;
                    """,
                    list(work[inv_cols].itertuples(index=False, name=None)),
                    page_size=batch_size,
                )

                # 5. sales_transactions
                sales_cols = ["transaction_id", "record_date", "store_id", "product_id", "units_sold", "sales_revenue"]
                execute_values(
                    cur,
                    """
                    INSERT INTO sales_transactions (
                        transaction_id, record_date, store_id, product_id, units_sold, sales_revenue
                    ) VALUES %s;
                    """,
                    list(work[sales_cols].itertuples(index=False, name=None)),
                    page_size=batch_size,
                )

                # 6. stock_adjustments
                adj_cols = ["transaction_id", "record_date", "store_id", "product_id", "stock_adjustment", "adjustment_ratio"]
                execute_values(
                    cur,
                    """
                    INSERT INTO stock_adjustments (
                        transaction_id, record_date, store_id, product_id, stock_adjustment, adjustment_ratio
                    ) VALUES %s;
                    """,
                    list(work[adj_cols].itertuples(index=False, name=None)),
                    page_size=batch_size,
                )

                # 7. anomaly_results
                anom_cols = [
                    "transaction_id", "store_id", "product_id", "observed_count",
                    "expected_count", "prediction_difference", "poisson_deviance_residual",
                    "anomaly_score", "anomaly_severity", "is_anomaly_pred", "discrepancy_direction",
                ]
                anom_df = work[anom_cols].copy()
                anom_df["is_anomaly_pred"] = anom_df["is_anomaly_pred"].astype(bool)
                execute_values(
                    cur,
                    """
                    INSERT INTO anomaly_results (
                        transaction_id, store_id, product_id, observed_count,
                        expected_count, prediction_difference, poisson_deviance_residual,
                        anomaly_score, anomaly_severity, is_anomaly_pred, discrepancy_direction
                    ) VALUES %s;
                    """,
                    list(anom_df.itertuples(index=False, name=None)),
                    page_size=batch_size,
                )

                # 8. loss_attribution
                attr_cols = ["transaction_id", "store_id", "product_id", "shift_id", "attributed_cause", "attribution_evidence"]
                execute_values(
                    cur,
                    """
                    INSERT INTO loss_attribution (
                        transaction_id, store_id, product_id, shift_id, attributed_cause, attribution_evidence
                    ) VALUES %s;
                    """,
                    list(work[attr_cols].itertuples(index=False, name=None)),
                    page_size=batch_size,
                )

            conn.commit()

        return {
            "backend": "postgresql",
            "status": "Persisted to all 8 PostgreSQL tables successfully.",
            "rows_persisted": len(scored_df),
        }

    def load_raw_inventory(self) -> Tuple[pd.DataFrame, str]:
        """
        Load inventory records from PostgreSQL if available and populated,
        falling back cleanly to the local CSV dataset.
        """
        available, _ = self.is_postgres_available()
        if available:
            try:
                query = """
                SELECT
                    ir.transaction_id,
                    ir.record_date AS date,
                    ir.store_id,
                    s.store_name,
                    ir.product_id,
                    p.product_name,
                    p.category,
                    ir.opening_stock,
                    ir.stock_received,
                    st.units_sold,
                    ir.expected_closing_stock,
                    ir.physical_closing_stock,
                    sa.stock_adjustment,
                    p.unit_cost,
                    p.selling_price,
                    p.supplier_id,
                    ir.shift_id,
                    es.shift_name,
                    ir.expiry_date,
                    ir.damaged_quantity,
                    ir.returned_quantity,
                    s.location
                FROM inventory_records ir
                JOIN stores s ON ir.store_id = s.store_id
                JOIN products p ON ir.product_id = p.product_id
                JOIN employee_shifts es ON ir.shift_id = es.shift_id
                JOIN sales_transactions st ON ir.transaction_id = st.transaction_id
                JOIN stock_adjustments sa ON ir.transaction_id = sa.transaction_id;
                """
                with self._connect() as conn:
                    df = pd.read_sql_query(query, conn)
                if not df.empty:
                    return df, "postgresql"
            except Exception:
                pass

        return pd.read_csv(self.csv_fallback_path), "csv_fallback"
