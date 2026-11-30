/**
 * Project TX-MGT-01: Express.js Backend Server (Pure JSON File Storage, No Database).
 * Serves REST API endpoints and the HTML/CSS/JS enterprise analytics frontend.
 */

const express = require("express");
const {
  DEFAULT_RISK_THRESHOLDS,
  FILES,
  ISOLATION_FOREST_CONFIG,
  POISSON_MODEL_CONFIG,
  PORT,
  PUBLIC_DIR,
} = require("./backend/config");
const { existsJson, readJson } = require("./backend/jsonStore");
const { runFullPipeline } = require("./backend/runPipeline");

const app = express();
app.use(express.json());
app.use(express.static(PUBLIC_DIR));

let storeCache = null;

function loadCacheFromJson() {
  const required = [
    FILES.METADATA,
    FILES.OVERVIEW,
    FILES.CELL_MATRIX,
    FILES.ANOMALY_RESULTS,
    FILES.ATTRIBUTION,
    FILES.HIGH_RISK,
    FILES.EVALUATION,
    FILES.RECOMMENDATIONS,
  ];
  if (!required.every(existsJson)) {
    return null;
  }
  return {
    metadata: readJson(FILES.METADATA),
    executiveOverview: readJson(FILES.OVERVIEW),
    cellMatrix: readJson(FILES.CELL_MATRIX),
    anomalyRecords: readJson(FILES.ANOMALY_RESULTS),
    attribution: readJson(FILES.ATTRIBUTION),
    highRiskInventory: readJson(FILES.HIGH_RISK),
    evaluation: readJson(FILES.EVALUATION),
    recommendations: readJson(FILES.RECOMMENDATIONS),
  };
}

async function ensureCacheReady() {
  if (storeCache) return storeCache;
  storeCache = loadCacheFromJson();
  if (!storeCache) {
    console.log("JSON cache missing; running full pipeline to initialize /data ...");
    storeCache = await runFullPipeline({ persist: true });
  }
  return storeCache;
}

function toCsv(rows, columns) {
  const escape = (val) => {
    const s = val === null || val === undefined ? "" : String(val);
    return s.includes(",") || s.includes('"') || s.includes("\n")
      ? `"${s.replace(/"/g, '""')}"`
      : s;
  };
  const header = columns.join(",");
  const lines = rows.map((r) => columns.map((c) => escape(r[c])).join(","));
  return [header, ...lines].join("\n");
}

function filterAnomalies(cache, query) {
  const { store, category, product, risk, startDate, endDate } = query;
  const riskList = risk ? String(risk).split(",").filter(Boolean) : [];

  const filterFn = (row) => {
    if (store && store !== "All" && row.store_name !== store && row.store_id !== store) return false;
    if (category && category !== "All" && row.category !== category) return false;
    if (product && product !== "All" && row.product_name !== product && row.product_id !== product) return false;
    if (riskList.length > 0 && !riskList.includes(row.anomaly_severity)) return false;
    return true;
  };

  const cells = cache.cellMatrix.filter(filterFn);
  const records = cache.anomalyRecords.filter((row) => {
    if (!filterFn(row)) return false;
    if (startDate && row.date < startDate) return false;
    if (endDate && row.date > endDate) return false;
    return true;
  });

  return { cells, records };
}

app.get("/api/health", async (_req, res, next) => {
  try {
    const cache = await ensureCacheReady();
    res.json({ status: "ok", storage: "json_file", metadata: cache.metadata });
  } catch (err) {
    next(err);
  }
});

app.get("/api/overview", async (_req, res, next) => {
  try {
    const cache = await ensureCacheReady();
    res.json({ metadata: cache.metadata, ...cache.executiveOverview });
  } catch (err) {
    next(err);
  }
});

app.get("/api/anomalies", async (req, res, next) => {
  try {
    const cache = await ensureCacheReady();
    const limit = Math.min(1000, Math.max(10, Number(req.query.limit || 250)));
    const { cells, records } = filterAnomalies(cache, req.query);

    const stores = Array.from(new Set(cache.cellMatrix.map((c) => c.store_name))).sort();
    const categories = Array.from(new Set(cache.cellMatrix.map((c) => c.category))).sort();
    const productsByCategory = {};
    for (const c of cache.cellMatrix) {
      if (!productsByCategory[c.category]) productsByCategory[c.category] = new Set();
      productsByCategory[c.category].add(c.product_name);
    }
    const productsMap = {};
    for (const [k, s] of Object.entries(productsByCategory)) {
      productsMap[k] = Array.from(s).sort();
    }

    const critHighCount = records.filter(
      (r) => r.anomaly_severity === "Critical Risk" || r.anomaly_severity === "High Risk"
    ).length;
    const totalFilteredLoss = Math.round(records.reduce((s, r) => s + r.estimated_financial_loss, 0) * 100) / 100;

    res.json({
      filterOptions: {
        stores,
        categories,
        productsByCategory: productsMap,
        dateRange: cache.metadata.date_range,
      },
      summary: {
        filteredRecords: records.length,
        critHighRecords: critHighCount,
        filteredLoss: totalFilteredLoss,
        flaggedCells: cells.length,
      },
      allCellsForPlot: cache.cellMatrix,
      cells: cells.slice(0, 200),
      records: records.slice(0, limit),
    });
  } catch (err) {
    next(err);
  }
});

app.get("/api/anomalies/export", async (req, res, next) => {
  try {
    const cache = await ensureCacheReady();
    const { records } = filterAnomalies(cache, req.query);
    const cols = [
      "transaction_id", "date", "store_id", "store_name", "product_id",
      "product_name", "category", "shift_name", "observed_count", "expected_count",
      "prediction_difference", "poisson_deviance_residual", "anomaly_score",
      "anomaly_severity", "estimated_financial_loss", "attributed_cause", "attribution_evidence",
    ];
    res.setHeader("Content-Type", "text/csv; charset=utf-8");
    res.setHeader("Content-Disposition", 'attachment; filename="tx_mgt_01_anomaly_report.csv"');
    res.send(toCsv(records, cols));
  } catch (err) {
    next(err);
  }
});

app.get("/api/attribution", async (_req, res, next) => {
  try {
    const cache = await ensureCacheReady();
    res.json(cache.attribution);
  } catch (err) {
    next(err);
  }
});

app.get("/api/high-risk", async (_req, res, next) => {
  try {
    const cache = await ensureCacheReady();
    res.json(cache.highRiskInventory);
  } catch (err) {
    next(err);
  }
});

app.get("/api/model-performance", async (_req, res, next) => {
  try {
    const cache = await ensureCacheReady();
    res.json(cache.evaluation);
  } catch (err) {
    next(err);
  }
});

app.get("/api/recommendations", async (req, res, next) => {
  try {
    const cache = await ensureCacheReady();
    const prio = req.query.priority ? String(req.query.priority).split(",").filter(Boolean) : [];
    const recs = prio.length > 0
      ? cache.recommendations.filter((r) => prio.includes(r.priority))
      : cache.recommendations;
    res.json({ recommendations: recs });
  } catch (err) {
    next(err);
  }
});

app.get("/api/recommendations/export", async (_req, res, next) => {
  try {
    const cache = await ensureCacheReady();
    const cols = ["priority", "focus_area", "target", "estimated_exposure", "supporting_evidence", "recommended_action"];
    res.setHeader("Content-Type", "text/csv; charset=utf-8");
    res.setHeader("Content-Disposition", 'attachment; filename="tx_mgt_01_recommendations.csv"');
    res.send(toCsv(cache.recommendations, cols));
  } catch (err) {
    next(err);
  }
});

app.post("/api/pipeline/recompute", async (req, res, next) => {
  try {
    const body = req.body || {};
    const rank = Math.min(6, Math.max(1, Number(body.rank || POISSON_MODEL_CONFIG.rank)));
    const l2Reg = Math.min(1.0, Math.max(0.005, Number(body.l2Reg || POISSON_MODEL_CONFIG.l2Reg)));
    const med = Number(body.medThreshold || DEFAULT_RISK_THRESHOLDS.medium);
    const high = Number(body.highThreshold || DEFAULT_RISK_THRESHOLDS.high);
    const crit = Number(body.criticalThreshold || DEFAULT_RISK_THRESHOLDS.critical);
    const contamination = Math.min(0.15, Math.max(0.01, Number(body.contamination || ISOLATION_FOREST_CONFIG.contamination)));

    const thresholds = {
      low: Math.min(DEFAULT_RISK_THRESHOLDS.low, med - 0.1),
      medium: med,
      high: Math.max(med + 0.1, high),
      critical: Math.max(high + 0.1, crit),
    };

    storeCache = await runFullPipeline({
      rank,
      l2Reg,
      thresholds,
      contamination,
      persist: true,
    });
    res.json({ status: "recomputed", metadata: storeCache.metadata });
  } catch (err) {
    next(err);
  }
});

app.use((err, _req, res, _next) => {
  console.error(err);
  res.status(500).json({ error: err.message || "Internal server error" });
});

if (require.main === module) {
  ensureCacheReady()
    .then(() => {
      app.listen(PORT, () => {
        console.log(`TX-MGT-01 Express server running at http://localhost:${PORT} (JSON File Storage)`);
      });
    })
    .catch((err) => {
      console.error("Failed to start server:", err);
      process.exit(1);
    });
}

module.exports = { app, ensureCacheReady };
