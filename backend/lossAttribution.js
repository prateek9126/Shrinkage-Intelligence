/**
 * Phase 5A: Inventory Loss Attribution Engine (Pure JS).
 * Attributes losses across Stores, Products, Categories, Time Windows, Shifts,
 * and Operational Signals (with explicit Unknown classification when signals
 * are insufficient and zero individual employee blame).
 */

const PERISHABLE_CATEGORIES = new Set(["Dairy & Chilled", "Fresh Produce", "Bakery", "Meat & Seafood"]);

function attributePotentialCauses(records) {
  for (let i = 0; i < records.length; i++) {
    const r = records[i];
    const pos = r.positive_discrepancy;
    const neg = r.negative_discrepancy;
    const absD = r.abs_discrepancy;
    const daysExp = r.days_to_expiry;
    const dmgGap = r.unadjusted_damage_gap;
    const dmg = r.damaged_quantity;
    const ret = r.returned_quantity;
    const adj = r.stock_adjustment;
    const adjRatio = r.adjustment_ratio;
    const paired = r.paired_opposite_discrepancy_flag === 1;
    const isPerish = PERISHABLE_CATEGORIES.has(r.category);
    const isAnom = r.is_anomaly_pred === 1;

    let cause = "Unknown";
    let evidence = `Discrepancy=${r.inventory_discrepancy} units, damage=${dmg}, adj=${adj}, days_to_expiry=${daysExp} — signals inconclusive (classified Unknown).`;

    if (!isAnom && absD <= 2) {
      cause = "Normal Variation";
      evidence = "Discrepancy within expected low-rank Poisson baseline.";
    } else if ((adj < 0 && absD >= 3) || (adjRatio >= 0.04 && absD >= 3 && dmg === 0 && !paired)) {
      cause = "Stock Recording Error";
      evidence = `Abnormal stock_adjustment=${adj} (adj_ratio=${(adjRatio * 100).toFixed(2)}%) paired with discrepancy=${r.inventory_discrepancy}.`;
    } else if (paired || (neg >= 3 && ret >= 1 && adj === 0 && dmg === 0)) {
      cause = "Mislabeling";
      evidence = `Opposite-sign SKU discrepancy in same store/category/date; discrepancy=${r.inventory_discrepancy}, returns=${ret}, damage=0.`;
    } else if (pos >= 2 && ((daysExp <= 2 && isPerish && dmg >= 1) || (dmgGap >= 2 && isPerish) || daysExp < 0)) {
      cause = "Spoilage / Expiry";
      evidence = `Days to expiry=${daysExp}, damaged_qty=${dmg}, unadjusted_damage_gap=${dmgGap} in perishable category.`;
    } else if (isAnom && pos >= 2 && dmg === 0 && adj === 0 && daysExp > 2) {
      cause = "Unexplained Discrepancy";
      evidence = `Missing ${pos} units with zero recorded damage, zero stock adjustment, and ${daysExp} days remaining shelf life.`;
    }

    r.attributed_cause = cause;
    r.attribution_evidence = evidence;
  }
  return records;
}

function runFullAttribution(records) {
  attributePotentialCauses(records);

  const storeMap = new Map();
  const prodMap = new Map();
  const catMap = new Map();
  const dailyMap = new Map();
  const weeklyMap = new Map();
  const monthlyMap = new Map();
  const shiftMap = new Map();
  const causeMap = new Map();
  const heatmapMap = new Map();

  for (const r of records) {
    // Store
    if (!storeMap.has(r.store_id)) {
      storeMap.set(r.store_id, {
        store_id: r.store_id, store_name: r.store_name, location: r.location,
        total_records: 0, total_available_units: 0, total_units_sold: 0,
        positive_discrepancy_units: 0, negative_discrepancy_units: 0,
        estimated_financial_loss: 0, surplus_value: 0, detected_anomalies: 0,
      });
    }
    const sm = storeMap.get(r.store_id);
    sm.total_records++;
    sm.total_available_units += r.total_available_units;
    sm.total_units_sold += r.units_sold;
    sm.positive_discrepancy_units += r.positive_discrepancy;
    sm.negative_discrepancy_units += r.negative_discrepancy;
    sm.estimated_financial_loss += r.estimated_financial_loss;
    sm.surplus_value += r.surplus_value;
    sm.detected_anomalies += r.is_anomaly_pred;

    // Product
    if (!prodMap.has(r.product_id)) {
      prodMap.set(r.product_id, {
        product_id: r.product_id, product_name: r.product_name, category: r.category,
        supplier_id: r.supplier_id, unit_cost: r.unit_cost,
        total_units_sold: 0, total_available_units: 0,
        positive_discrepancy_units: 0, negative_discrepancy_units: 0,
        estimated_financial_loss: 0, detected_anomalies: 0, affected_days: 0,
      });
    }
    const pm = prodMap.get(r.product_id);
    pm.total_units_sold += r.units_sold;
    pm.total_available_units += r.total_available_units;
    pm.positive_discrepancy_units += r.positive_discrepancy;
    pm.negative_discrepancy_units += r.negative_discrepancy;
    pm.estimated_financial_loss += r.estimated_financial_loss;
    pm.detected_anomalies += r.is_anomaly_pred;
    if (r.positive_discrepancy > 0) pm.affected_days++;

    // Category
    if (!catMap.has(r.category)) {
      catMap.set(r.category, {
        category: r.category, skuSet: new Set(), total_units_sold: 0, total_available_units: 0,
        positive_discrepancy_units: 0, negative_discrepancy_units: 0,
        estimated_financial_loss: 0, surplus_value: 0, detected_anomalies: 0,
      });
    }
    const cm = catMap.get(r.category);
    cm.skuSet.add(r.product_id);
    cm.total_units_sold += r.units_sold;
    cm.total_available_units += r.total_available_units;
    cm.positive_discrepancy_units += r.positive_discrepancy;
    cm.negative_discrepancy_units += r.negative_discrepancy;
    cm.estimated_financial_loss += r.estimated_financial_loss;
    cm.surplus_value += r.surplus_value;
    cm.detected_anomalies += r.is_anomaly_pred;

    // Daily
    if (!dailyMap.has(r.date)) {
      dailyMap.set(r.date, {
        date: r.date, positive_discrepancy_units: 0, negative_discrepancy_units: 0,
        estimated_financial_loss: 0, units_sold: 0, detected_anomalies: 0, inventory_value: 0,
      });
    }
    const dm = dailyMap.get(r.date);
    dm.positive_discrepancy_units += r.positive_discrepancy;
    dm.negative_discrepancy_units += r.negative_discrepancy;
    dm.estimated_financial_loss += r.estimated_financial_loss;
    dm.units_sold += r.units_sold;
    dm.detected_anomalies += r.is_anomaly_pred;
    dm.inventory_value += r.inventory_value;

    // Weekly
    if (!weeklyMap.has(r.year_week)) {
      weeklyMap.set(r.year_week, { year_week: r.year_week, positive_discrepancy_units: 0, estimated_financial_loss: 0, detected_anomalies: 0 });
    }
    const wm = weeklyMap.get(r.year_week);
    wm.positive_discrepancy_units += r.positive_discrepancy;
    wm.estimated_financial_loss += r.estimated_financial_loss;
    wm.detected_anomalies += r.is_anomaly_pred;

    // Monthly
    if (!monthlyMap.has(r.year_month)) {
      monthlyMap.set(r.year_month, { year_month: r.year_month, positive_discrepancy_units: 0, negative_discrepancy_units: 0, estimated_financial_loss: 0, units_sold: 0, detected_anomalies: 0 });
    }
    const mm = monthlyMap.get(r.year_month);
    mm.positive_discrepancy_units += r.positive_discrepancy;
    mm.negative_discrepancy_units += r.negative_discrepancy;
    mm.estimated_financial_loss += r.estimated_financial_loss;
    mm.units_sold += r.units_sold;
    mm.detected_anomalies += r.is_anomaly_pred;

    // Shift
    if (!shiftMap.has(r.shift_id)) {
      shiftMap.set(r.shift_id, {
        shift_id: r.shift_id, shift_name: r.shift_name, total_records: 0,
        positive_discrepancy_units: 0, estimated_financial_loss: 0,
        detected_anomalies: 0, unexplained_events: 0,
      });
    }
    const shm = shiftMap.get(r.shift_id);
    shm.total_records++;
    shm.positive_discrepancy_units += r.positive_discrepancy;
    shm.estimated_financial_loss += r.estimated_financial_loss;
    shm.detected_anomalies += r.is_anomaly_pred;
    if (r.attributed_cause === "Unexplained Discrepancy") shm.unexplained_events++;

    // Cause
    if (!causeMap.has(r.attributed_cause)) {
      causeMap.set(r.attributed_cause, {
        attributed_cause: r.attributed_cause, record_count: 0,
        positive_discrepancy_units: 0, negative_discrepancy_units: 0, estimated_financial_loss: 0,
      });
    }
    const cam = causeMap.get(r.attributed_cause);
    cam.record_count++;
    cam.positive_discrepancy_units += r.positive_discrepancy;
    cam.negative_discrepancy_units += r.negative_discrepancy;
    cam.estimated_financial_loss += r.estimated_financial_loss;

    // Heatmap Store x Category
    const hk = `${r.store_name}|${r.category}`;
    heatmapMap.set(hk, (heatmapMap.get(hk) || 0) + r.estimated_financial_loss);
  }

  const storeAttribution = Array.from(storeMap.values())
    .map((s) => ({
      ...s,
      estimated_financial_loss: Math.round(s.estimated_financial_loss * 100) / 100,
      surplus_value: Math.round(s.surplus_value * 100) / 100,
      shrinkage_pct: Math.round((s.positive_discrepancy_units / Math.max(1, s.total_available_units)) * 100000) / 1000,
      anomaly_rate_pct: Math.round((s.detected_anomalies / Math.max(1, s.total_records)) * 10000) / 100,
    }))
    .sort((a, b) => b.shrinkage_pct - a.shrinkage_pct);

  const productAttribution = Array.from(prodMap.values())
    .map((p) => ({
      ...p,
      estimated_financial_loss: Math.round(p.estimated_financial_loss * 100) / 100,
      shrinkage_pct: Math.round((p.positive_discrepancy_units / Math.max(1, p.total_available_units)) * 100000) / 1000,
    }))
    .sort((a, b) => b.estimated_financial_loss - a.estimated_financial_loss);

  const totalCatLoss = Array.from(catMap.values()).reduce((acc, c) => acc + c.estimated_financial_loss, 0);
  const categoryAttribution = Array.from(catMap.values())
    .map((c) => ({
      category: c.category,
      sku_count: c.skuSet.size,
      total_units_sold: c.total_units_sold,
      total_available_units: c.total_available_units,
      positive_discrepancy_units: c.positive_discrepancy_units,
      negative_discrepancy_units: c.negative_discrepancy_units,
      estimated_financial_loss: Math.round(c.estimated_financial_loss * 100) / 100,
      surplus_value: Math.round(c.surplus_value * 100) / 100,
      detected_anomalies: c.detected_anomalies,
      shrinkage_pct: Math.round((c.positive_discrepancy_units / Math.max(1, c.total_available_units)) * 100000) / 1000,
      loss_share_pct: Math.round((c.estimated_financial_loss / Math.max(1e-6, totalCatLoss)) * 10000) / 100,
    }))
    .sort((a, b) => b.estimated_financial_loss - a.estimated_financial_loss);

  const daily = Array.from(dailyMap.values()).sort((a, b) => (a.date < b.date ? -1 : 1));
  const meanDaily = daily.reduce((s, d) => s + d.estimated_financial_loss, 0) / Math.max(1, daily.length);
  const stdDaily = Math.max(
    1.0,
    Math.sqrt(daily.reduce((s, d) => s + Math.pow(d.estimated_financial_loss - meanDaily, 2), 0) / Math.max(1, daily.length - 1))
  );
  for (const d of daily) {
    d.estimated_financial_loss = Math.round(d.estimated_financial_loss * 100) / 100;
    d.inventory_value = Math.round(d.inventory_value * 100) / 100;
    d.loss_zscore = Math.round(((d.estimated_financial_loss - meanDaily) / stdDaily) * 100) / 100;
    d.is_unusual_window = d.loss_zscore >= 2.0;
  }

  const weekly = Array.from(weeklyMap.values())
    .map((w) => ({ ...w, estimated_financial_loss: Math.round(w.estimated_financial_loss * 100) / 100 }))
    .sort((a, b) => (a.year_week < b.year_week ? -1 : 1));

  const monthly = Array.from(monthlyMap.values())
    .map((m) => ({ ...m, estimated_financial_loss: Math.round(m.estimated_financial_loss * 100) / 100 }))
    .sort((a, b) => (a.year_month < b.year_month ? -1 : 1));

  const shiftAttribution = Array.from(shiftMap.values())
    .map((sh) => ({
      ...sh,
      estimated_financial_loss: Math.round(sh.estimated_financial_loss * 100) / 100,
      anomaly_rate_pct: Math.round((sh.detected_anomalies / Math.max(1, sh.total_records)) * 10000) / 100,
      unexplained_rate_pct: Math.round((sh.unexplained_events / Math.max(1, sh.total_records)) * 10000) / 100,
    }))
    .sort((a, b) => b.unexplained_rate_pct - a.unexplained_rate_pct);

  const causeSummary = Array.from(causeMap.values())
    .map((c) => ({ ...c, estimated_financial_loss: Math.round(c.estimated_financial_loss * 100) / 100 }))
    .sort((a, b) => b.estimated_financial_loss - a.estimated_financial_loss);

  const storeNames = storeAttribution.map((s) => s.store_name).sort();
  const catNames = categoryAttribution.map((c) => c.category).sort();
  const heatmapValues = storeNames.map((sName) =>
    catNames.map((cName) => Math.round((heatmapMap.get(`${sName}|${cName}`) || 0) * 100) / 100)
  );

  return {
    storeAttribution,
    productAttribution,
    categoryAttribution,
    timeAttribution: { daily, weekly, monthly },
    shiftAttribution,
    causeSummary,
    heatmap: { storeNames, catNames, values: heatmapValues },
  };
}

module.exports = { attributePotentialCauses, runFullAttribution };
