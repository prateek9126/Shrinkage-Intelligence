/**
 * Centralized configuration for Project TX-MGT-01 (Node.js + Express + JSON Store).
 */

const path = require("path");

const PROJECT_ROOT = path.resolve(__dirname, "..");
const DATA_DIR = path.join(PROJECT_ROOT, "data");
const PUBLIC_DIR = path.join(PROJECT_ROOT, "public");

const FILES = {
  RAW_INVENTORY: path.join(DATA_DIR, "retail_inventory.json"),
  STORES: path.join(DATA_DIR, "stores.json"),
  PRODUCTS: path.join(DATA_DIR, "products.json"),
  SHIFTS: path.join(DATA_DIR, "shifts.json"),
  ANOMALY_RESULTS: path.join(DATA_DIR, "anomaly_results.json"),
  CELL_MATRIX: path.join(DATA_DIR, "store_sku_matrix.json"),
  ATTRIBUTION: path.join(DATA_DIR, "loss_attribution.json"),
  HIGH_RISK: path.join(DATA_DIR, "high_risk_inventory.json"),
  EVALUATION: path.join(DATA_DIR, "model_evaluation.json"),
  RECOMMENDATIONS: path.join(DATA_DIR, "recommendations.json"),
  OVERVIEW: path.join(DATA_DIR, "executive_overview.json"),
  METADATA: path.join(DATA_DIR, "pipeline_metadata.json"),
};

const DEFAULT_RISK_THRESHOLDS = {
  low: 1.65,
  medium: 2.33,
  high: 3.09,
  critical: 3.72,
};

const POISSON_MODEL_CONFIG = {
  rank: 3,
  l2Reg: 0.05,
  maxIter: 220,
  robustClip: 2.5,
  randomState: 42,
};

const ISOLATION_FOREST_CONFIG = {
  nTrees: 80,
  sampleSize: 256,
  contamination: 0.06,
  randomState: 42,
};

const SCENARIO_LABELS = [
  "Normal variation",
  "Theft-like unexplained discrepancy",
  "Spoilage",
  "Mislabeling",
  "Recording error",
];

module.exports = {
  PROJECT_ROOT,
  DATA_DIR,
  PUBLIC_DIR,
  FILES,
  DEFAULT_RISK_THRESHOLDS,
  POISSON_MODEL_CONFIG,
  ISOLATION_FOREST_CONFIG,
  SCENARIO_LABELS,
  PORT: Number(process.env.PORT || 4000),
};
