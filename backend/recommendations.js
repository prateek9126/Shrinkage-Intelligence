/**
 * Phase 5B: Evidence-Backed Retail Loss-Prevention Recommendations Engine (Pure JS).
 */

function medianVal(arr) {
  const s = arr.slice().sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 === 0 ? 0.5 * (s[mid - 1] + s[mid]) : s[mid];
}

function generateRecommendations(records, cellMatrix, attribution) {
  const recs = [];
  const { storeAttribution, productAttribution, shiftAttribution, timeAttribution } = attribution;
  const anomRecords = records.filter((r) => r.is_anomaly_pred === 1);

  // 1. High-shrinkage stores above median
  const medShrink = medianVal(storeAttribution.map((s) => s.shrinkage_pct));
  for (const row of storeAttribution.slice(0, 3)) {
    if (row.shrinkage_pct > medShrink) {
      recs.push({
        priority: "High",
        focus_area: "Store Audit & Cycle Counting",
        target: `${row.store_name} (${row.store_id})`,
        estimated_exposure: row.estimated_financial_loss,
        supporting_evidence: `Shrinkage rate ${row.shrinkage_pct.toFixed(3)}% (chain median ${medShrink.toFixed(3)}%), ${row.detected_anomalies.toLocaleString()} detected anomalies, total estimated loss $${row.estimated_financial_loss.toLocaleString("en-US", { minimumFractionDigits: 2 })}.`,
        recommended_action: `Schedule weekly blind cycle counts on top-10 discrepant SKUs at ${row.store_name} and audit POS/receiving reconciliation logs.`,
      });
    }
  }

  // 2. Critical Store-SKU Poisson hotspots
  const critCells = cellMatrix.filter((c) => c.anomaly_severity === "Critical Risk").slice(0, 3);
  for (const row of critCells) {
    recs.push({
      priority: "Critical",
      focus_area: "Store-SKU Pocket Investigation",
      target: `${row.store_id} x ${row.product_name}`,
      estimated_exposure: row.estimated_financial_loss,
      supporting_evidence: `Observed ${row.observed_count} missing units vs. expected ${row.expected_count.toFixed(1)} (Poisson deviance=${row.poisson_deviance_residual.toFixed(2)}, score=${row.anomaly_score.toFixed(2)}).`,
      recommended_action: `Conduct targeted shelf-to-backroom audit for ${row.product_id} at ${row.store_id} and verify high-value display security and replenishment check-ins.`,
    });
  }

  // 3. Spoilage / Expiry
  const spoilRows = anomRecords.filter((r) => r.attributed_cause === "Spoilage / Expiry");
  if (spoilRows.length > 0) {
    const spoilCat = new Map();
    let totalSpoilLoss = 0;
    for (const r of spoilRows) {
      totalSpoilLoss += r.estimated_financial_loss;
      const prev = spoilCat.get(r.category) || { category: r.category, loss: 0, events: 0 };
      prev.loss += r.estimated_financial_loss;
      prev.events++;
      spoilCat.set(r.category, prev);
    }
    const topSpoil = Array.from(spoilCat.values()).sort((a, b) => b.loss - a.loss)[0];
    recs.push({
      priority: "High",
      focus_area: "Expiry & Markdown Controls",
      target: `${topSpoil.category} (Perishable Cold-Chain)`,
      estimated_exposure: Math.round(topSpoil.loss * 100) / 100,
      supporting_evidence: `${topSpoil.events.toLocaleString()} anomalous spoilage/expiry events detected in ${topSpoil.category} totaling $${topSpoil.loss.toFixed(2)} (chain spoilage anomaly loss: $${totalSpoilLoss.toFixed(2)}).`,
      recommended_action: "Enforce FEFO rotation checks at 48-hour expiry horizon, automate markdown triggers, and mandate timely write-off entry in stock_adjustment.",
    });
  }

  // 4. Stock Recording Error
  const recErrRows = anomRecords.filter((r) => r.attributed_cause === "Stock Recording Error");
  if (recErrRows.length > 0) {
    let totalLoss = 0;
    let totalSurplus = 0;
    const byStore = new Map();
    for (const r of recErrRows) {
      totalLoss += r.estimated_financial_loss;
      totalSurplus += r.surplus_value;
      const prev = byStore.get(r.store_id) || { store_id: r.store_id, store_name: r.store_name, events: 0 };
      prev.events++;
      byStore.set(r.store_id, prev);
    }
    const topStore = Array.from(byStore.values()).sort((a, b) => b.events - a.events)[0];
    recs.push({
      priority: "Medium",
      focus_area: "Adjustment Sign & ERP Controls",
      target: `Chain-wide Adjustment Workflow (Top: ${topStore.store_name})`,
      estimated_exposure: Math.round(totalLoss * 100) / 100,
      supporting_evidence: `${recErrRows.length.toLocaleString()} anomalies linked to abnormal/negative stock adjustments (surplus value: $${totalSurplus.toFixed(2)}; highest frequency at ${topStore.store_id} with ${topStore.events} events).`,
      recommended_action: "Add dual-approval and sign-validation prompts in inventory software for manual adjustments exceeding 4% of available stock.",
    });
  }

  // 5. Mislabeling
  const misRows = anomRecords.filter((r) => r.attributed_cause === "Mislabeling");
  if (misRows.length > 0) {
    let totalLoss = 0;
    const byCat = new Map();
    for (const r of misRows) {
      totalLoss += r.estimated_financial_loss;
      const prev = byCat.get(r.category) || { category: r.category, events: 0 };
      prev.events++;
      byCat.set(r.category, prev);
    }
    const topCat = Array.from(byCat.values()).sort((a, b) => b.events - a.events)[0];
    recs.push({
      priority: "Medium",
      focus_area: "Barcode & SKU Labeling Integrity",
      target: `${topCat.category} Variant SKUs`,
      estimated_exposure: Math.round(totalLoss * 100) / 100,
      supporting_evidence: `${misRows.length.toLocaleString()} paired opposite-sign discrepancy events detected (leading category: ${topCat.category} with ${topCat.events} events).`,
      recommended_action: "Audit shelf-tag barcodes and checkout PLU mappings for look-alike SKU variants (e.g., regular vs. zero-sugar or fresh vs. sensitive pack variants).",
    });
  }

  // 6. Shift operational verification
  const topShift = shiftAttribution[0];
  recs.push({
    priority: "Medium",
    focus_area: "Shift Handover & Receiving Verification",
    target: `${topShift.shift_name} Shift Operations (${topShift.shift_id})`,
    estimated_exposure: topShift.estimated_financial_loss,
    supporting_evidence: `${topShift.shift_name} shift shows the highest unexplained discrepancy rate (${topShift.unexplained_rate_pct.toFixed(2)}%, ${topShift.unexplained_events} events). Operational process correlation only — not evidence of individual misconduct.`,
    recommended_action: `Standardize receiving sign-offs and end-of-shift inventory handover counts during ${topShift.shift_name} operations.`,
  });

  // 7. Top exposed product
  const topProd = productAttribution[0];
  recs.push({
    priority: "High",
    focus_area: "High-Value SKU Protection",
    target: `${topProd.product_name} (${topProd.product_id})`,
    estimated_exposure: topProd.estimated_financial_loss,
    supporting_evidence: `Rank #1 SKU by financial loss ($${topProd.estimated_financial_loss.toFixed(2)}), ${topProd.positive_discrepancy_units.toLocaleString()} missing units across ${topProd.detected_anomalies} anomalies.`,
    recommended_action: `Implement daily spot-counts and supplier delivery quantity verification for ${topProd.product_id}.`,
  });

  // 8. Unusual time window
  const unusualDays = timeAttribution.daily.filter((d) => d.is_unusual_window);
  if (unusualDays.length > 0) {
    const peakDay = unusualDays.slice().sort((a, b) => b.estimated_financial_loss - a.estimated_financial_loss)[0];
    recs.push({
      priority: "Low",
      focus_area: "Peak Loss Window Audit",
      target: `Peak Loss Date ${peakDay.date}`,
      estimated_exposure: peakDay.estimated_financial_loss,
      supporting_evidence: `${unusualDays.length} days exceeded +2.0 SD daily loss threshold; peak day reached $${peakDay.estimated_financial_loss.toFixed(2)} (z=${peakDay.loss_zscore.toFixed(2)}).`,
      recommended_action: "Cross-check promotional surges and bulk supplier deliveries on peak-zscore dates against late receiving postings.",
    });
  }

  const rankMap = { Critical: 0, High: 1, Medium: 2, Low: 3 };
  return recs.sort((a, b) => {
    if (rankMap[a.priority] !== rankMap[b.priority]) return rankMap[a.priority] - rankMap[b.priority];
    return b.estimated_exposure - a.estimated_exposure;
  });
}

module.exports = { generateRecommendations };
