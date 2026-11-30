"""
Centralized configuration for Project TX-MGT-01.
Contains project paths, configurable anomaly thresholds, and environment settings.
"""

from pathlib import Path
import os
from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
DATABASE_DIR = PROJECT_ROOT / "database"

DEFAULT_DATASET_PATH = DATASET_DIR / "retail_inventory.csv"
DEFAULT_PROCESSED_PATH = DATASET_DIR / "processed_inventory.csv"

# Ensure directories exist
for _dir in (DATASET_DIR, MODELS_DIR, REPORTS_DIR, DATABASE_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# Configurable Poisson Deviance Residual Risk Thresholds
# Under a calibrated Poisson model, deviance residuals d_ij follow approximately N(0, 1)
# under the null hypothesis of normal variation.
DEFAULT_RISK_THRESHOLDS = {
    "low": 1.65,       # ~95th percentile one-sided normal tail (p < 0.05)
    "medium": 2.33,    # ~99th percentile one-sided normal tail (p < 0.01)
    "high": 3.09,      # ~99.9th percentile one-sided normal tail (p < 0.001)
    "critical": 3.72,  # ~99.99th percentile one-sided normal tail (p < 0.0001)
}

# Poisson Matrix Model Hyperparameters
POISSON_MODEL_CONFIG = {
    "rank": 3,
    "l2_reg": 0.05,
    "max_iter": 300,
    "random_state": 42,
}

# Isolation Forest Baseline Hyperparameters
ISOLATION_FOREST_CONFIG = {
    "n_estimators": 150,
    "contamination": 0.06,
    "random_state": 42,
}

# PostgreSQL Configuration (with environment variables)
DB_CONFIG = {
    "host": os.getenv("PGHOST", "localhost"),
    "port": int(os.getenv("PGPORT", "5432")),
    "dbname": os.getenv("PGDATABASE", "retail_shrinkage_db"),
    "user": os.getenv("PGUSER", "postgres"),
    "password": os.getenv("PGPASSWORD", ""),
}

# Synthetic ground-truth label constants (prototype evaluation only)
SCENARIO_LABELS = [
    "Normal variation",
    "Theft-like unexplained discrepancy",
    "Spoilage",
    "Mislabeling",
    "Recording error",
]

ANOMALY_LABELS = {
    "Theft-like unexplained discrepancy",
    "Spoilage",
    "Mislabeling",
    "Recording error",
}
