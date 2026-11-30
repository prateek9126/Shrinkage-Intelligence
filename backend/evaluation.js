/**
 * Phase 4B: Comparative Evaluation & ROC-AUC Engine (Pure JS).
 * Evaluates Rule-Based Threshold, Isolation Forest, and Low-Rank Poisson
 * against synthetic prototype ground-truth labels (`is_anomaly_gt`, `scenario_label`).
 */

function computeRocCurveAndAuc(yTrue, yScore, maxPoints = 150) {
  const n = yTrue.length;
  const idx = Array.from({ length: n }, (_, i) => i);
  idx.sort((a, b) => yScore[b] - yScore[a]);

  let totalPos = 0;
  for (let i = 0; i < n; i++) totalPos += yTrue[i];
  const totalNeg = n - totalPos;
  if (totalPos === 0 || totalNeg === 0) {
    return { auc: NaN, fpr: [0, 1], tpr: [0, 1] };
  }

  let tp = 0;
  let fp = 0;
  const fprs = [0];
  const tprs = [0];
  let auc = 0;
  let prevFpr = 0;
  let prevTpr = 0;

  let i = 0;
  while (i < n) {
    const scoreVal = yScore[idx[i]];
    while (i < n && yScore[idx[i]] === scoreVal) {
      if (yTrue[idx[i]] === 1) tp++;
      else fp++;
      i++;
    }
    const fpr = fp / totalNeg;
    const tpr = tp / totalPos;
    auc += ((fpr - prevFpr) * (tpr + prevTpr)) / 2.0;
    fprs.push(fpr);
    tprs.push(tpr);
    prevFpr = fpr;
    prevTpr = tpr;
  }

  // Downsample curve cleanly for fast frontend rendering
  let outFpr = fprs;
  let outTpr = tprs;
  if (fprs.length > maxPoints) {
    outFpr = [];
    outTpr = [];
    for (let k = 0; k < maxPoints; k++) {
      const pos = Math.round((k / (maxPoints - 1)) * (fprs.length - 1));
      outFpr.push(Math.round(fprs[pos] * 10000) / 10000);
      outTpr.push(Math.round(tprs[pos] * 10000) / 10000);
    }
  }

  return { auc: Math.round(auc * 10000) / 10000, fpr: outFpr, tpr: outTpr };
}

function evaluateSingleModel(records, predKey, scoreKey, modelName) {
  let tp = 0;
  let fp = 0;
  let tn = 0;
  let fn = 0;
  let totalGtLoss = 0;
  let detectedGtLoss = 0;
  let flaggedTotalLoss = 0;
  const storeCov = new Set();
  const skuCov = new Set();

  const n = records.length;
  const yTrue = new Uint8Array(n);
  const yScore = new Float64Array(n);

  for (let i = 0; i < n; i++) {
    const r = records[i];
    const gt = r.is_anomaly_gt ? 1 : 0;
    const pred = r[predKey] ? 1 : 0;
    yTrue[i] = gt;
    yScore[i] = r[scoreKey] || 0;

    if (gt === 1 && pred === 1) tp++;
    else if (gt === 0 && pred === 1) fp++;
    else if (gt === 0 && pred === 0) tn++;
    else fn++;

    if (gt === 1) {
      totalGtLoss += r.estimated_financial_loss;
      if (pred === 1) detectedGtLoss += r.estimated_financial_loss;
    }
    if (pred === 1) {
      flaggedTotalLoss += r.estimated_financial_loss;
      storeCov.add(r.store_id);
      skuCov.add(r.product_id);
    }
  }

  const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
  const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
  const fpr = fp + tn > 0 ? fp / (fp + tn) : 0;
  const roc = computeRocCurveAndAuc(yTrue, yScore);

  return {
    metrics: {
      model: modelName,
      detected_anomalies: tp + fp,
      true_positives: tp,
      false_positives: fp,
      true_negatives: tn,
      false_negatives: fn,
      precision: Math.round(precision * 10000) / 10000,
      recall: Math.round(recall * 10000) / 10000,
      f1_score: Math.round(f1 * 10000) / 10000,
      false_positive_rate: Math.round(fpr * 10000) / 10000,
      roc_auc: roc.auc,
      detected_gt_loss: Math.round(detectedGtLoss * 100) / 100,
      total_gt_loss: Math.round(totalGtLoss * 100) / 100,
      loss_capture_pct: Math.round((detectedGtLoss / Math.max(1e-6, totalGtLoss)) * 10000) / 100,
      flagged_total_loss: Math.round(flaggedTotalLoss * 100) / 100,
      stores_covered: storeCov.size,
      skus_covered: skuCov.size,
    },
    rocCurve: { model: modelName, fpr: roc.fpr, tpr: roc.tpr },
  };
}

function evaluateModels(records) {
  const rRule = evaluateSingleModel(records, "rule_pred", "rule_score", "Rule-Based Threshold");
  const rIF = evaluateSingleModel(records, "iforest_pred", "iforest_score", "Isolation Forest");
  const rPois = evaluateSingleModel(records, "is_anomaly_pred", "anomaly_score", "Low-Rank Poisson");

  const scenarioMap = new Map();
  const addRow = (key, r) => {
    if (!scenarioMap.has(key)) {
      scenarioMap.set(key, { scenario_label: key, record_count: 0, rule: 0, iforest: 0, poisson: 0 });
    }
    const s = scenarioMap.get(key);
    s.record_count++;
    if (r.rule_pred) s.rule++;
    if (r.iforest_pred) s.iforest++;
    if (r.is_anomaly_pred) s.poisson++;
  };

  for (const r of records) {
    addRow(r.scenario_label, r);
    if (r.scenario_detail === "Sudden demand spike (normal accuracy)") {
      addRow("Normal: Sudden demand spike", r);
    }
  }

  const scenarioBreakdown = Array.from(scenarioMap.values()).map((s) => ({
    scenario_label: s.scenario_label,
    record_count: s.record_count,
    rule_flagged: s.rule,
    rule_rate_pct: Math.round((s.rule / Math.max(1, s.record_count)) * 10000) / 100,
    iforest_flagged: s.iforest,
    iforest_rate_pct: Math.round((s.iforest / Math.max(1, s.record_count)) * 10000) / 100,
    poisson_flagged: s.poisson,
    poisson_rate_pct: Math.round((s.poisson / Math.max(1, s.record_count)) * 10000) / 100,
  }));

  return {
    comparison: [rRule.metrics, rIF.metrics, rPois.metrics],
    rocCurves: [rPois.rocCurve, rIF.rocCurve, rRule.rocCurve],
    scenarioBreakdown,
  };
}

module.exports = { evaluateModels };
