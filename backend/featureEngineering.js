/**
 * Phase 2: Data Cleaning, Feature Engineering & Cross-Sectional Matrix Builder (Pure JS).
 */

function parseIsoDayMs(isoStr) {
  return Date.parse(`${isoStr}T00:00:00Z`);
}

function getYearWeek(isoStr) {
  const d = new Date(`${isoStr}T00:00:00Z`);
  const jan1 = new Date(Date.UTC(d.getUTCFullYear(), 0, 1));
  const dayOfYear = Math.floor((d - jan1) / 86400000);
  const week = Math.floor((dayOfYear + ((jan1.getUTCDay() + 6) % 7)) / 7);
  return `${d.getUTCFullYear()}-W${String(week).padStart(2, "0")}`;
}

function engineerFeaturesAndMatrices(rawRecords) {
  // Sort by store_id, product_id, date for rolling demand baseline
  const records = rawRecords.slice().sort((a, b) => {
    if (a.store_id !== b.store_id) return a.store_id < b.store_id ? -1 : 1;
    if (a.product_id !== b.product_id) return a.product_id < b.product_id ? -1 : 1;
    return a.date < b.date ? -1 : a.date > b.date ? 1 : 0;
  });

  // Global SKU mean units_sold for cold-start rolling window
  const skuSum = new Map();
  const skuCnt = new Map();
  for (const r of records) {
    skuSum.set(r.product_id, (skuSum.get(r.product_id) || 0) + r.units_sold);
    skuCnt.set(r.product_id, (skuCnt.get(r.product_id) || 0) + 1);
  }

  // First pass: core inventory accounting, financial loss/surplus, and rolling demand z-score
  let prevPair = "";
  const windowQueue = [];
  let winSum = 0;
  let winSumSq = 0;

  // Also track (store_id|category|date) -> maxPos, maxNeg for mislabeling operational signal
  const catDayMaxPos = new Map();
  const catDayMaxNeg = new Map();

  const enriched = new Array(records.length);

  for (let i = 0; i < records.length; i++) {
    const r = records[i];
    const expectedClosing = r.opening_stock + r.stock_received - r.units_sold - r.stock_adjustment;
    const disc = expectedClosing - r.physical_closing_stock;
    const posDisc = disc > 0 ? disc : 0;
    const negDisc = disc < 0 ? -disc : 0;
    const absDisc = Math.abs(disc);
    const totalAvail = Math.max(1, r.opening_stock + r.stock_received);

    const estLoss = Math.round(posDisc * r.unit_cost * 100) / 100;
    const surplusVal = Math.round(negDisc * r.unit_cost * 100) / 100;
    const invVal = Math.round(r.physical_closing_stock * r.unit_cost * 100) / 100;
    const shrinkPct = Math.round((posDisc / totalAvail) * 10000) / 100;
    const daysToExpiry = Math.round((parseIsoDayMs(r.expiry_date) - parseIsoDayMs(r.date)) / 86400000);
    const unadjustedDamageGap = Math.max(0, r.damaged_quantity - Math.max(0, r.stock_adjustment));
    const adjRatio = Math.round((Math.abs(r.stock_adjustment) / totalAvail) * 10000) / 10000;

    // Rolling 14-day demand z-score per store-SKU
    const pairKey = `${r.store_id}|${r.product_id}`;
    if (pairKey !== prevPair) {
      prevPair = pairKey;
      windowQueue.length = 0;
      winSum = 0;
      winSumSq = 0;
    }

    let demandMean;
    let demandStd;
    if (windowQueue.length >= 3) {
      const n = windowQueue.length;
      demandMean = winSum / n;
      const variance = Math.max(0, winSumSq / n - demandMean * demandMean);
      demandStd = Math.max(1.0, Math.sqrt((variance * n) / Math.max(1, n - 1)));
    } else {
      demandMean = skuSum.get(r.product_id) / skuCnt.get(r.product_id);
      demandStd = Math.max(1.0, Math.sqrt(demandMean));
    }
    const demandZ = Math.round(((r.units_sold - demandMean) / demandStd) * 1000) / 1000;

    windowQueue.push(r.units_sold);
    winSum += r.units_sold;
    winSumSq += r.units_sold * r.units_sold;
    if (windowQueue.length > 14) {
      const dropped = windowQueue.shift();
      winSum -= dropped;
      winSumSq -= dropped * dropped;
    }

    const catDayKey = `${r.store_id}|${r.category}|${r.date}`;
    if (posDisc > (catDayMaxPos.get(catDayKey) || 0)) catDayMaxPos.set(catDayKey, posDisc);
    if (negDisc > (catDayMaxNeg.get(catDayKey) || 0)) catDayMaxNeg.set(catDayKey, negDisc);

    enriched[i] = {
      ...r,
      expected_closing_stock: expectedClosing,
      inventory_discrepancy: disc,
      positive_discrepancy: posDisc,
      negative_discrepancy: negDisc,
      abs_discrepancy: absDisc,
      total_available_units: totalAvail,
      estimated_financial_loss: estLoss,
      surplus_value: surplusVal,
      inventory_value: invVal,
      sales_revenue: Math.round(r.units_sold * r.selling_price * 100) / 100,
      shrinkage_pct: shrinkPct,
      days_to_expiry: daysToExpiry,
      is_near_expiry: daysToExpiry <= 2 ? 1 : 0,
      is_expired: daysToExpiry < 0 ? 1 : 0,
      unadjusted_damage_gap: unadjustedDamageGap,
      adjustment_ratio: adjRatio,
      negative_adjustment_flag: r.stock_adjustment < 0 ? 1 : 0,
      demand_zscore: demandZ,
      year_month: r.date.slice(0, 7),
      year_week: getYearWeek(r.date),
      paired_opposite_discrepancy_flag: 0,
    };
  }

  // Second pass: set paired opposite discrepancy flag + build Store x SKU matrices
  const storeSet = new Set();
  const prodSet = new Set();
  for (const row of enriched) {
    storeSet.add(row.store_id);
    prodSet.add(row.product_id);
    if (row.abs_discrepancy >= 3) {
      const k = `${row.store_id}|${row.category}|${row.date}`;
      if ((catDayMaxPos.get(k) || 0) >= 3 && (catDayMaxNeg.get(k) || 0) >= 3) {
        row.paired_opposite_discrepancy_flag = 1;
      }
    }
  }

  const storeIds = Array.from(storeSet).sort();
  const productIds = Array.from(prodSet).sort();
  const storeIndex = new Map(storeIds.map((id, idx) => [id, idx]));
  const prodIndex = new Map(productIds.map((id, idx) => [id, idx]));
  const nS = storeIds.length;
  const nP = productIds.length;

  const makeMat = () => Array.from({ length: nS }, () => new Float64Array(nP));
  const countMatrix = makeMat();
  const surplusMatrix = makeMat();
  const lossMatrix = makeMat();
  const salesMatrix = makeMat();
  const obsDaysMatrix = makeMat();

  const storeMetaMap = new Map();
  const prodMetaMap = new Map();

  for (const row of enriched) {
    const si = storeIndex.get(row.store_id);
    const pj = prodIndex.get(row.product_id);
    countMatrix[si][pj] += row.positive_discrepancy;
    surplusMatrix[si][pj] += row.negative_discrepancy;
    lossMatrix[si][pj] += row.estimated_financial_loss;
    salesMatrix[si][pj] += row.units_sold;
    obsDaysMatrix[si][pj] += 1;

    if (!storeMetaMap.has(row.store_id)) {
      storeMetaMap.set(row.store_id, { store_id: row.store_id, store_name: row.store_name, location: row.location });
    }
    if (!prodMetaMap.has(row.product_id)) {
      prodMetaMap.set(row.product_id, {
        product_id: row.product_id,
        product_name: row.product_name,
        category: row.category,
        unit_cost: row.unit_cost,
        supplier_id: row.supplier_id,
      });
    }
  }

  return {
    records: enriched,
    matrices: {
      storeIds,
      productIds,
      storeIndex,
      prodIndex,
      countMatrix,
      surplusMatrix,
      lossMatrix,
      salesMatrix,
      obsDaysMatrix,
      storeMetaMap,
      prodMetaMap,
    },
  };
}

module.exports = { engineerFeaturesAndMatrices };
