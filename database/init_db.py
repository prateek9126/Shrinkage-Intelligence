"""
Database initialization & data loading CLI script for Project TX-MGT-01.
Initializes PostgreSQL schema from database/schema.sql and optionally runs the
full pipeline to populate the database (or writes CSV fallback if PostgreSQL is offline).
"""

from __future__ import annotations

import argparse

from src.database import DatabaseManager
from src.pipeline import run_full_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Initialize PostgreSQL schema and populate inventory analytics tables.")
    parser.add_argument("--schema-only", action="store_true", help="Only verify connection and create schema.")
    args = parser.parse_args()

    db = DatabaseManager()
    available, msg = db.is_postgres_available()
    print(f"Database status: {msg}")

    if args.schema_only:
        if available:
            db.initialize_schema()
            print("PostgreSQL schema initialized successfully.")
        else:
            print("PostgreSQL unavailable; skipping schema creation (CSV fallback remains active).")
        return

    artifacts = run_full_pipeline(persist_db=True)
    print("Pipeline + persistence result:", artifacts["db_status"])


if __name__ == "__main__":
    main()
