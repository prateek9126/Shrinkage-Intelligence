/**
 * End-to-End Node.js Pipeline Orchestrator (Pure JS + JSON File Storage).
 * Reads data/retail_inventory.json -> Feature Engineering -> Store x SKU Matrix ->
 * Low-Rank Poisson Model -> Baselines -> Evaluation -> Loss Attribution ->
 * Recommendations -> Persists JSON artifacts to /data.
 */

const {
  DEFAULT_RISK_THRESHOLDS,
  FILES,
  ISOLATION_FOREST_CONFIG,
  POISSON_MODEL_CONFIG,
} = require("./config");
const { generateRetailDataset } = require("./dataGenerator");
const { existsJson, readJson, writeJson, writeJsonArrayStream } = require("./jsonStore");
const { engineerFeaturesAndMatrices } = require("./featureEngineering");
const { PoissonAnomalyDetector } = require("./poissonModel");
const { IsolationForestBaseline, RuleBasedDetector } = require("./baselineModels");
const { evaluateModels } = require("./evaluation");
const { runFullAttribution } = require("./lossAttribution");
const { generateRecommendations } = require("./recommendations");

function buildDiscrepancyHistogram(records) {
  const posBins = new Map();
  const negBins = new Map();
  for (const r of records) {
    const d = r.inventory_discrepancy;
    if (d === 0 || d < -20 || d > 20) continue;
    if (d > 0) posBins.set(d, (posBins.get(d) || 0) + 1);
    else negBins.set(d, (negBins.get(d) || 0) + 1);
  }
  const xPos = Array.from(posBins.keys()).sort((a, b) => a - b);
  const xNeg = Array.from(negBins.keys()).sort((a, b) => a - b);
  return {
    missing: { x: xPos, y: xPos.map((k) => posBins.get(k)) },
    surplus: { x: xNeg, y: xNeg.map((k) => negBins.get(k)) },
  };
}

async function runFullPipeline({
  rank = POISSON_MODEL_CONFIG.rank,
  l2Reg = POISSON_MODEL_CONFIG.l2Reg,
  thresholds = DEFAULT_RISK_THRESHOLDS,
  contamination = ISOLATION_FOREST_CONFIG.contamination,
  persist = true,
  rawRecordsOverride = null,
} = {}) {
  const t0 = Date.now();
  let rawRecords = rawRecordsOverride;
  if (!rawRecords) {
    if (!existsJson(FILES.RAW_INVENTORY)) {
      const gen = await generateRetailDataset({ persistJson: true });
      rawRecords = gen.records;
    } else {
      rawRecords = readJson(FILES.RAW_INVENTORY);
    }
  }

  const { records, matrices } = engineerFeaturesAndMatrices(rawRecords);

  // Core Low-Rank Poisson Model
  const poissonDetector = new PoissonAnomalyDetector({
    rank,
    l2Reg,
    thresholds,
  }).fit(matrices);

  const cellMatrix = poissonDetector.scoreStoreSkuMatrix(matrices);
  poissonDetector.scoreRecords(records, matrices);

  // Baselines
  new RuleBasedDetector().scoreRecords(records);
  const iforest = new IsolationForestBaseline({ contamination }).fit(records);
  iforest.scoreRecords(records);

  // Loss Attribution & Recommendations
  const attribution = runFullAttribution(records);
  const recommendations = generateRecommendations(records, cellMatrix, attribution);
  const evaluation = evaluateModels(records);

  // Executive Overview summary
  let maxDate = "";
  let minDate = "9999-12-31";
  let totalLoss = 0;
  let totalSurplus = 0;
  let totalPosUnits = 0;
  let totalNegUnits = 0;
  let totalAvail = 0;
  let totalAnomalies = 0;
  const affectedSkus = new Set();

  for (const r of records) {
    if (r.date > maxDate) maxDate = r.date;
    if (r.date < minDate) minDate = r.date;
    totalLoss += r.estimated_financial_loss;
    totalSurplus += r.surplus_value;
    totalPosUnits += r.positive_discrepancy;
    totalNegUnits += r.negative_discrepancy;
    totalAvail += r.total_available_units;
    if (r.is_anomaly_pred === 1) {
      totalAnomalies++;
      affectedSkus.add(r.product_id);
    }
  }

  let latestInvValue = 0;
  for (const r of records) {
    if (r.date === maxDate) latestInvValue += r.inventory_value;
  }
  const avgDailyInvValue =
    attribution.timeAttribution.daily.reduce((s, d) => s + d.inventory_value, 0) /
    Math.max(1, attribution.timeAttribution.daily.length);

  const medStoreShrink = (() => {
    const arr = attribution.storeAttribution.map((s) => s.shrinkage_pct).sort((a, b) => a - b);
    const mid = Math.floor(arr.length / 2);
    return arr.length % 2 === 0 ? 0.5 * (arr[mid - 1] + arr[mid]) : arr[mid];
  })();
  const highRiskStores = attribution.storeAttribution.filter((s) => s.shrinkage_pct > medStoreShrink * 1.15).length;

  const executiveOverview = {
    kpis: {
      total_inventory_value: Math.round(latestInvValue * 100) / 100,
      avg_daily_inventory_value: Math.round(avgDailyInvValue * 100) / 100,
      total_estimated_shrinkage: Math.round(totalLoss * 100) / 100,
      total_surplus_value: Math.round(totalSurplus * 100) / 100,
      shrinkage_pct: Math.round((totalPosUnits / Math.max(1, totalAvail)) * 10000) / 100,
      missing_units: totalPosUnits,
      surplus_units: totalNegUnits,
      affected_products: affectedSkus.size,
      total_products: matrices.productIds.length,
      high_risk_stores: highRiskStores,
      total_stores: matrices.storeIds.length,
      total_anomalies: totalAnomalies,
      anomaly_rate_pct: Math.round((totalAnomalies / Math.max(1, records.length)) * 10000) / 100,
      critical_matrix_cells: cellMatrix.filter((c) => c.anomaly_severity === "Critical Risk").length,
    },
    monthlyTrend: attribution.timeAttribution.monthly,
    storeComparison: attribution.storeAttribution,
    categoryShrinkage: attribution.categoryAttribution,
    discrepancyHistogram: buildDiscrepancyHistogram(records),
  };

  // High-Risk Inventory snapshot
  const expiringByCat = new Map();
  let expiringLoss = 0;
  let expiringCount = 0;
  let unusualLoss = 0;
  let unusualCount = 0;
  const unusualRecords = [];

  for (const r of records) {
    if (r.days_to_expiry <= 2) {
      expiringLoss += r.estimated_financial_loss;
      expiringCount++;
      const prev = expiringByCat.get(r.category) || { category: r.category, near_expiry_loss: 0, near_expiry_units: 0 };
      prev.near_expiry_loss += r.estimated_financial_loss;
      prev.near_expiry_units += r.positive_discrepancy;
      expiringByCat.set(r.category, prev);
    }
    if (
      r.adjustment_ratio >= 0.04 ||
      r.negative_adjustment_flag === 1 ||
      r.anomaly_severity === "High Risk" ||
      r.anomaly_severity === "Critical Risk"
    ) {
      unusualLoss += r.estimated_financial_loss;
      unusualCount++;
      unusualRecords.push(r);
    }
  }
  unusualRecords.sort((a, b) => b.anomaly_score - a.anomaly_score || b.adjustment_ratio - a.adjustment_ratio);

  const highRiskInventory = {
    summary: {
      high_critical_cells: cellMatrix.filter((c) => c.anomaly_severity === "High Risk" || c.anomaly_severity === "Critical Risk").length,
      expiring_loss: Math.round(expiringLoss * 100) / 100,
      expiring_records: expiringCount,
      unusual_movement_loss: Math.round(unusualLoss * 100) / 100,
      unusual_movement_records: unusualCount,
      top_sku_loss: attribution.productAttribution[0].estimated_financial_loss,
      top_sku_name: attribution.productAttribution[0].product_name,
    },
    frequentlyAffectedProducts: attribution.productAttribution.slice().sort((a, b) => b.detected_anomalies - a.detected_anomalies).slice(0, 15),
    expiringByCategory: Array.from(expiringByCat.values())
      .map((e) => ({ ...e, near_expiry_loss: Math.round(e.near_expiry_loss * 100) / 100 }))
      .sort((a, b) => b.near_expiry_loss - a.near_expiry_loss),
    highRiskCells: cellMatrix.filter((c) => c.anomaly_severity === "High Risk" || c.anomaly_severity === "Critical Risk"),
    unusualMovements: unusualRecords.slice(0, 200),
  };

  // Record-level anomaly export view (all records with anomaly_score >= low threshold, sorted descending)
  const anomalyRecords = records
    .filter((r) => r.anomaly_score >= thresholds.low || r.is_anomaly_pred === 1)
    .sort((a, b) => b.anomaly_score - a.anomaly_score || b.estimated_financial_loss - a.estimated_financial_loss)
    .map((r) => ({
      transaction_id: r.transaction_id,
      date: r.date,
      store_id: r.store_id,
      store_name: r.store_name,
      product_id: r.product_id,
      product_name: r.product_name,
      category: r.category,
      shift_name: r.shift_name,
      expected_closing_stock: r.expected_closing_stock,
      physical_closing_stock: r.physical_closing_stock,
      inventory_discrepancy: r.inventory_discrepancy,
      observed_count: r.observed_count,
      expected_count: r.expected_count,
      prediction_difference: r.prediction_difference,
      poisson_deviance_residual: r.poisson_deviance_residual,
      anomaly_score: r.anomaly_score,
      anomaly_severity: r.anomaly_severity,
      is_anomaly_pred: r.is_anomaly_pred,
      estimated_financial_loss: r.estimated_financial_loss,
      attributed_cause: r.attributed_cause,
      attribution_evidence: r.attribution_evidence,
    }));

  const metadata = {
    project_id: "TX-MGT-01",
    storage_backend: "json_file",
    date_range: [minDate, maxDate],
    total_records: records.length,
    poisson_fit: poissonDetector.posModel.fitSummary,
    config: { rank, l2Reg, thresholds, contamination },
    runtime_ms: Date.now() - t0,
    generated_at: new Date().toISOString(),
  };

  const attributionOutput = {
    ...attribution,
    evidenceSamples: anomalyRecords.slice(0, 120),
  };

  if (persist) {
    writeJson(FILES.OVERVIEW, executiveOverview);
    writeJson(FILES.CELL_MATRIX, cellMatrix);
    await writeJsonArrayStream(FILES.ANOMALY_RESULTS, anomalyRecords);
    writeJson(FILES.ATTRIBUTION, attributionOutput);
    writeJson(FILES.HIGH_RISK, highRiskInventory);
    writeJson(FILES.EVALUATION, evaluation);
    writeJson(FILES.RECOMMENDATIONS, recommendations, true);
    writeJson(FILES.METADATA, metadata, true);
  }

  return {
    metadata,
    executiveOverview,
    cellMatrix,
    anomalyRecords,
    attribution: attributionOutput,
    highRiskInventory,
    evaluation,
    recommendations,
  };
}

if (require.main === module) {
  runFullPipeline({ persist: true })
    .then((res) => {
      console.log("Pipeline completed in", res.metadata.runtime_ms, "ms");
      console.log("Poisson fit:", res.metadata.poisson_fit);
      console.log("Comparison table:");
      console.table(res.evaluation.comparison);
    })
    .catch((err) => {
      console.error(err);
      process.exit(1);
    });
}

module.exports = { runFullPipeline };
