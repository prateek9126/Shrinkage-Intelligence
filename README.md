# AI-Powered Retail Inventory Shrinkage Detection & Loss Attribution System

**Project ID:** `TX-MGT-01`  
**Stack:** HTML5, CSS3, Vanilla JavaScript, Plotly.js, Node.js, Express.js, and JSON File Storage (No Database)  
**Methodology Inspiration:** *"Fixing Inventory Inaccuracies at Scale"* — Vivek F. Farias, Andrew A. Li, Tianyi Peng (*Manufacturing & Service Operations Management*, 2024, DOI: `10.1287/msom.2023.0146`).

---

## 1. Architecture Overview

- **Frontend (`public/`):** Pure HTML, CSS, and Vanilla JavaScript enterprise analytics dashboard powered by Plotly.js for interactive charts, Store × Category loss heatmaps, ROC curves, confusion matrices, filtering, and CSV report downloads.
- **Backend (`server.js`, `backend/`):** Node.js + Express.js REST API and pure-JavaScript analytical engine implementing:
  - Reproducible synthetic 12-store × 100-SKU × 10-category × 180-day inventory generator (`216,000` records)
  - Accounting validation, feature engineering, and cross-sectional Store × SKU matrix construction
  - Strictly positive exponential-link **Low-Rank Poisson Matrix Model** ($\lambda_{ij} = \exp(\mu + a_i + b_j + \mathbf{u}_i^\top \mathbf{v}_j) > 0$) fitted via bounded-influence Armijo IRLS gradient descent
  - Entrywise Poisson deviance residuals, exact Poisson tail Z-scores, and configurable severity tiers
  - Pure-JS **Isolation Forest** and **Rule-Based Threshold** comparative baselines
  - Multi-dimensional **Loss Attribution Engine** (Store, Product, Category, Time Windows, Shift operational timing, Operational Cause & Evidence) and **Recommendations Engine**
- **Storage (`data/`):** 100% file-based JSON storage (`retail_inventory.json`, `stores.json`, `products.json`, `shifts.json`, `store_sku_matrix.json`, `anomaly_results.json`, `loss_attribution.json`, `high_risk_inventory.json`, `model_evaluation.json`, `recommendations.json`, `executive_overview.json`, `pipeline_metadata.json`). No database required.

> **Research & Evaluation Notice:** This implementation is inspired by Farias, Li, & Peng (2024) and does not claim to reproduce the exact optimization algorithm or theoretical guarantees of the original paper. All `scenario_label` / `is_anomaly_gt` values are synthetic prototype labels and do not represent real-world employee misconduct or production accuracy.

---

## 2. Project Structure

```text
├── server.js                           # Express.js REST API & static frontend server
├── package.json                        # Node.js scripts & Express dependency
├── backend/
│   ├── config.js                       # File paths, thresholds, model hyperparameters
│   ├── jsonStore.js                    # Pure JSON file persistence & streaming writer
│   ├── mathUtils.js                    # Seeded PRNG, Poisson tail SF, inverse normal CDF
│   ├── dataGenerator.js                # 216,000-row synthetic JSON dataset generator
│   ├── featureEngineering.js           # Discrepancies, expiry/spike signals, Store x SKU matrix
│   ├── poissonModel.js                 # Low-Rank Poisson model & entrywise detector
│   ├── baselineModels.js               # Pure-JS Isolation Forest & Rule-Based baselines
│   ├── evaluation.js                   # Precision, Recall, F1, FPR, ROC-AUC, scenarios
│   ├── lossAttribution.js              # Store/Product/Category/Time/Shift/Cause attribution
│   ├── recommendations.js              # Evidence-backed loss prevention action generator
│   └── runPipeline.js                  # End-to-end pipeline writing /data/*.json
├── public/
│   ├── index.html                      # 6-page enterprise SPA shell
│   ├── css/styles.css                  # Responsive enterprise UI stylesheet
│   └── js/
│       ├── api.js                      # Fetch wrapper for /api/* endpoints
│       ├── charts.js                   # Plotly.js visualization suite
│       └── app.js                      # Navigation, filtering, tables, CSV exports
├── data/                               # Generated JSON datasets & analytical stores
└── tests-node/
    └── pipeline.test.js                # Node.js built-in test suite
```

---

## 3. Exact Installation & Run Commands

### Prerequisites
- **Node.js 18+** (tested on Node.js `v22.18.0` and `npm 10.9.3`)

### Setup & Run

```powershell
# 1. Install dependencies
npm install

# 2. Generate the 216,000-row synthetic JSON dataset in /data
npm run generate

# 3. Run the analytical pipeline & persist JSON outputs in /data
npm run pipeline

# 4. Run automated Node.js unit and API tests
npm test

# 5. Start the Express.js server & HTML/CSS/JS dashboard (default port 4000)
npm start
```

Open `http://localhost:4000` in your browser (override the port anytime with `$env:PORT=5050; npm start`).

---

## 4. Observed Prototype Evaluation Summary (Pure JS Engine)

On the 216,000-row synthetic JSON dataset (`12` stores × `100` SKUs × `180` days):

| Model | Detected | Precision | Recall | F1-Score | FPR | ROC-AUC | GT Loss Captured |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Low-Rank Poisson** | 7,278 | **0.9486** | 0.8715 | **0.9084** | **0.0018** | **0.9968** | \$312,037.11 (93.74%) |
| **Isolation Forest** | 12,960 | 0.5391 | 0.8820 | 0.6692 | 0.0287 | 0.9873 | \$309,388.10 (92.95%) |
| **Rule-Based Threshold** | 7,922 | 0.9788 | 0.9788 | 0.9788 | 0.0008 | 0.9998 | \$330,313.80 (99.23%) |
