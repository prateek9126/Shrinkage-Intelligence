/**
 * Pure-JS Reproducible Synthetic Retail Inventory Dataset Generator.
 * Generates 12 stores x 100 SKUs x 10 categories x 180 days (216,000 records)
 * and persists the dataset to JSON files in /data (no database).
 */

const { FILES, SCENARIO_LABELS } = require("./config");
const { writeJson, writeJsonArrayStream } = require("./jsonStore");
const { createRng } = require("./mathUtils");

const STORES_CATALOG = [
  { store_id: "STR-001", store_name: "Manhattan Midtown Flagship", location: "New York, NY", format: "Urban Flagship", volume_factor: 1.45, shrink_factor: 1.15 },
  { store_id: "STR-002", store_name: "Brooklyn Park Slope Market", location: "Brooklyn, NY", format: "Urban Supermarket", volume_factor: 1.15, shrink_factor: 1.00 },
  { store_id: "STR-003", store_name: "Jersey City Express", location: "Jersey City, NJ", format: "Express Urban", volume_factor: 0.85, shrink_factor: 1.55 },
  { store_id: "STR-004", store_name: "Boston Back Bay Grocer", location: "Boston, MA", format: "Urban Supermarket", volume_factor: 1.10, shrink_factor: 0.90 },
  { store_id: "STR-005", store_name: "Philadelphia Suburban Hub", location: "Philadelphia, PA", format: "Suburban Superstore", volume_factor: 1.30, shrink_factor: 0.85 },
  { store_id: "STR-006", store_name: "Chicago Loop Fresh", location: "Chicago, IL", format: "Express Urban", volume_factor: 0.95, shrink_factor: 1.50 },
  { store_id: "STR-007", store_name: "Austin Domain Superstore", location: "Austin, TX", format: "Suburban Superstore", volume_factor: 1.25, shrink_factor: 0.80 },
  { store_id: "STR-008", store_name: "Seattle Pike Provisions", location: "Seattle, WA", format: "Urban Supermarket", volume_factor: 1.05, shrink_factor: 1.05 },
  { store_id: "STR-009", store_name: "San Diego Coastal Market", location: "San Diego, CA", format: "Suburban Superstore", volume_factor: 0.90, shrink_factor: 0.95 },
  { store_id: "STR-010", store_name: "Denver Mile High Mart", location: "Denver, CO", format: "Regional Hyper", volume_factor: 1.20, shrink_factor: 0.90 },
  { store_id: "STR-011", store_name: "Atlanta Midtown Corner", location: "Atlanta, GA", format: "Express Urban", volume_factor: 0.88, shrink_factor: 1.45 },
  { store_id: "STR-012", store_name: "Miami Brickell Fresh", location: "Miami, FL", format: "Urban Flagship", volume_factor: 1.35, shrink_factor: 1.20 },
];

const CATEGORY_SPECS = {
  "Dairy & Chilled": {
    products: ["Whole Milk 1L", "Greek Yogurt 500g", "Cheddar Block 250g", "Salted Butter 200g", "Almond Milk Unsweetened 1L", "Paneer Fresh 200g", "Cream Cheese 225g", "Probiotic Kefir 750ml", "Mozzarella Shredded 200g", "Heavy Whipping Cream 500ml"],
    costRange: [1.6, 5.2], shelfLife: [10, 24], baseDemand: [14, 34], perishable: true, portability: 0.35,
  },
  "Fresh Produce": {
    products: ["Organic Bananas 1kg", "Honeycrisp Apples 1kg", "Hass Avocados 4pk", "Baby Spinach 250g", "Vine Tomatoes 500g", "Blueberries 170g", "Romaine Hearts 3pk", "Red Bell Peppers 3pk", "Seedless Grapes 750g", "Fresh Strawberries 400g"],
    costRange: [1.2, 4.8], shelfLife: [4, 9], baseDemand: [16, 40], perishable: true, portability: 0.25,
  },
  Bakery: {
    products: ["Sourdough Loaf 600g", "Whole Wheat Bread 500g", "Butter Croissants 4pk", "Multigrain Bagels 6pk", "Brioche Buns 6pk", "Artisan Baguette 300g", "Blueberry Muffins 4pk", "Cinnamon Rolls 4pk", "Focaccia Rosemary 400g", "Pita Pockets 6pk"],
    costRange: [1.4, 4.5], shelfLife: [3, 7], baseDemand: [10, 28], perishable: true, portability: 0.20,
  },
  Beverages: {
    products: ["Sparkling Mineral Water 6pk", "Cold Brew Coffee 1L", "Orange Juice 100% 1L", "Cola Classic 6pk", "Cola Zero Sugar 6pk", "Green Tea Honey 500ml", "Electrolyte Hydration 750ml", "Oat Barista Blend 1L", "Craft Kombucha 473ml", "Energy Drink 4pk"],
    costRange: [1.5, 7.5], shelfLife: [90, 300], baseDemand: [15, 38], perishable: false, portability: 0.65,
  },
  "Packaged Food": {
    products: ["Extra Virgin Olive Oil 750ml", "Basmati Rice 2kg", "Artisan Pasta Penne 500g", "Marinara Sauce Jar 680g", "Rolled Oats 1kg", "Peanut Butter Creamy 500g", "Organic Quinoa 750g", "Canned Chickpeas 400g", "Chicken Broth Carton 1L", "Maple Syrup Pure 375ml"],
    costRange: [1.8, 11.5], shelfLife: [180, 540], baseDemand: [8, 22], perishable: false, portability: 0.45,
  },
  "Snacks & Confectionery": {
    products: ["Sea Salt Kettle Chips 200g", "Dark Chocolate 70% 100g", "Roasted Almonds 250g", "Protein Energy Bar 5pk", "Trail Mix Berry Nut 300g", "Pretzel Crisps 200g", "Artisan Popcorn 150g", "Gummy Fruit Bites 180g", "Cashew Butter Cups 120g", "Cheese Crackers 220g"],
    costRange: [1.5, 6.8], shelfLife: [120, 360], baseDemand: [12, 32], perishable: false, portability: 0.80,
  },
  "Meat & Seafood": {
    products: ["Chicken Breast Fillets 500g", "Atlantic Salmon Fillet 400g", "Lean Ground Beef 500g", "Turkey Bacon 340g", "Wild Shrimp Peeled 400g", "Pork Tenderloin 500g", "Grass-Fed Ribeye 350g", "Smoked Salmon Slices 200g", "Chicken Thighs Boneless 600g", "Cod Fillets 400g"],
    costRange: [4.5, 14.5], shelfLife: [4, 8], baseDemand: [7, 20], perishable: true, portability: 0.85,
  },
  "Frozen Foods": {
    products: ["Margherita Stone Pizza 420g", "Vanilla Bean Ice Cream 500ml", "Mixed Berry Medley 600g", "Vegetable Dumplings 400g", "Crispy Chicken Tenders 500g", "Edamame Shelled 450g", "Frozen Sweet Corn 500g", "Gelato Salted Caramel 473ml", "Veggie Burger Patties 4pk", "Garlic Shrimp Skillet 450g"],
    costRange: [2.2, 7.8], shelfLife: [180, 365], baseDemand: [8, 20], perishable: false, portability: 0.30,
  },
  "Personal Care": {
    products: ["Hydrating Facial Cleanser 200ml", "Electric Toothbrush Heads 4pk", "Anti-Dandruff Shampoo 400ml", "Vitamin C Serum 30ml", "Deodorant Stick 75g", "Body Lotion Shea 400ml", "Razor Cartridges 4pk", "SPF 50 Mineral Sunscreen 150ml", "Whitening Toothpaste 120g", "Lip Balm Trio 3pk"],
    costRange: [2.8, 16.5], shelfLife: [365, 730], baseDemand: [5, 16], perishable: false, portability: 0.95,
  },
  "Household & FMCG": {
    products: ["Liquid Laundry Detergent Fresh 1.5L", "Liquid Laundry Detergent Sensitive 1.5L", "Dishwasher Pods 32ct", "Paper Towels Ultra 6pk", "Bath Tissue 12pk", "All-Purpose Cleaner Spray 750ml", "Heavy Duty Trash Bags 40ct", "Dish Soap Lemon 650ml", "Disinfecting Wipes 75ct", "Aluminum Foil Heavy 15m"],
    costRange: [2.1, 12.0], shelfLife: [365, 900], baseDemand: [6, 18], perishable: false, portability: 0.40,
  },
};

const SHIFTS = [
  { shift_id: "SHF-01", shift_name: "Morning" },
  { shift_id: "SHF-02", shift_name: "Afternoon" },
  { shift_id: "SHF-03", shift_name: "Night" },
];

function addDaysIso(startIso, offsetDays) {
  const d = new Date(`${startIso}T00:00:00Z`);
  d.setUTCDate(d.getUTCDate() + offsetDays);
  return d.toISOString().slice(0, 10);
}

function getDayOfWeekUtc(isoDate) {
  const d = new Date(`${isoDate}T00:00:00Z`);
  // Convert Sun=0..Sat=6 -> Mon=0..Sun=6
  return (d.getUTCDay() + 6) % 7;
}

function buildProductCatalog(rng) {
  const products = [];
  let skuIdx = 1;
  const entries = Object.entries(CATEGORY_SPECS);
  for (let catIdx = 0; catIdx < entries.length; catIdx++) {
    const [category, spec] = entries[catIdx];
    for (let pOffset = 0; pOffset < spec.products.length; pOffset++) {
      const unitCost = Math.round(rng.uniform(spec.costRange[0], spec.costRange[1]) * 100) / 100;
      const margin = rng.uniform(0.24, 0.46);
      const sellingPrice = Math.round(unitCost * (1.0 + margin) * 100) / 100;
      const shelfLife = rng.randInt(spec.shelfLife[0], spec.shelfLife[1] + 1);
      const baseDemand = rng.uniform(spec.baseDemand[0], spec.baseDemand[1]);
      const supplierNum = catIdx * 2 + (pOffset % 2) + 1;
      products.push({
        product_id: `SKU-${String(skuIdx).padStart(3, "0")}`,
        product_name: spec.products[pOffset],
        category,
        unit_cost: unitCost,
        selling_price: sellingPrice,
        supplier_id: `SUP-${String(supplierNum).padStart(2, "0")}`,
        shelf_life_days: shelfLife,
        base_demand: baseDemand,
        perishable: spec.perishable,
        portability: spec.portability,
      });
      skuIdx++;
    }
  }
  return products;
}

async function generateRetailDataset({
  numDays = 180,
  startDate = "2026-04-01",
  seed = 42,
  persistJson = true,
} = {}) {
  const rng = createRng(seed);
  const stores = STORES_CATALOG;
  const products = buildProductCatalog(rng);
  const nStores = stores.length;
  const nSkus = products.length;

  // Latent rank-3 store and SKU factors
  const storeFactors = Array.from({ length: nStores }, () => [rng.normal(0, 0.22), rng.normal(0, 0.22), rng.normal(0, 0.22)]);
  const skuFactors = Array.from({ length: nSkus }, () => [rng.normal(0, 0.25), rng.normal(0, 0.25), rng.normal(0, 0.25)]);

  const latentAffinity = Array.from({ length: nStores }, (_, i) =>
    Array.from({ length: nSkus }, (_, j) =>
      storeFactors[i][0] * skuFactors[j][0] +
      storeFactors[i][1] * skuFactors[j][1] +
      storeFactors[i][2] * skuFactors[j][2]
    )
  );

  const baselineDailyRate = Array.from({ length: nStores }, (_, i) => {
    const storeShrink = Math.log(stores[i].shrink_factor);
    return Array.from({ length: nSkus }, (_, j) => {
      const p = products[j];
      const skuShrink =
        0.35 * (p.perishable ? 1 : 0) +
        0.15 * p.portability +
        0.65 * Math.log1p(p.base_demand / 12.0);
      const raw = Math.exp(-2.65 + storeShrink + skuShrink + 0.35 * latentAffinity[i][j]);
      return Math.min(0.90, Math.max(0.015, raw));
    });
  });

  // Theft pockets
  const highRiskStores = [0, 2, 5, 10, 11];
  const portableSkus = [];
  for (let j = 0; j < nSkus; j++) {
    if (products[j].portability >= 0.65 && products[j].unit_cost >= 3.2) portableSkus.push(j);
  }
  const theftPockets = new Set();
  for (const sIdx of highRiskStores) {
    const chosen = rng.choiceWithoutReplacement(portableSkus, Math.min(8, portableSkus.length));
    for (const pIdx of chosen) theftPockets.add(`${sIdx}:${pIdx}`);
  }

  // Mislabeling pairs
  const mislabelPairs = [
    [33, 34], [90, 91], [0, 4], [60, 62], [10, 11], [50, 55],
  ];
  const mislabelEvents = new Map();
  const eligStart = Math.min(10, Math.max(1, Math.floor(numDays / 3)));
  const eligEnd = Math.max(eligStart + 1, numDays - 2);
  const eligDays = [];
  for (let d = eligStart; d < eligEnd; d++) eligDays.push(d);

  for (let sIdx = 0; sIdx < nStores; sIdx++) {
    for (const [pA, pB] of mislabelPairs) {
      if (rng.rand() < 0.65 && eligDays.length > 0) {
        const nEv = Math.min(eligDays.length, rng.randInt(3, 7));
        const chosenDays = rng.choiceWithoutReplacement(eligDays, nEv);
        for (const dIdx of chosenDays) {
          const qty = rng.randInt(4, 13);
          mislabelEvents.set(`${sIdx}:${pA}:${dIdx}`, qty);
          mislabelEvents.set(`${sIdx}:${pB}:${dIdx}`, -qty);
        }
      }
    }
  }

  // Sudden demand spike windows (Scenario 7)
  const spikeWindows = new Set();
  const spikeStart = Math.min(7, Math.max(1, Math.floor(numDays / 4)));
  const spikeEnd = Math.max(spikeStart + 1, numDays - 2);
  const spikePool = [];
  for (let d = spikeStart; d < spikeEnd; d++) spikePool.push(d);
  for (let sIdx = 0; sIdx < nStores; sIdx++) {
    if (spikePool.length > 0) {
      const chosen = rng.choiceWithoutReplacement(spikePool, Math.min(10, spikePool.length));
      for (const dIdx of chosen) spikeWindows.add(`${sIdx}:${dIdx}`);
    }
  }

  const baseDemMatrix = Array.from({ length: nStores }, (_, i) =>
    Array.from({ length: nSkus }, (_, j) =>
      stores[i].volume_factor * products[j].base_demand * Math.exp(0.15 * latentAffinity[i][j])
    )
  );

  const currentStock = Array.from({ length: nStores }, (_, i) =>
    Array.from({ length: nSkus }, (_, j) =>
      Math.min(350, Math.max(12, Math.floor(baseDemMatrix[i][j] * rng.uniform(3.5, 5.5))))
    )
  );

  const batchExpiryRem = Array.from({ length: nStores }, () =>
    Array.from({ length: nSkus }, (_, j) => {
      const sl = products[j].shelf_life_days;
      return rng.randInt(Math.max(2, Math.floor(sl / 3)), sl + 1);
    })
  );

  const skuIndices = Array.from({ length: nSkus }, (_, j) => j);
  const records = [];
  let txnCounter = 1;

  for (let t = 0; t < numDays; t++) {
    const dateStr = addDaysIso(startDate, t);
    const dow = getDayOfWeekUtc(dateStr);
    const weekendMult = dow >= 4 ? 1.22 : 0.94;

    const spikeSkusByStore = new Array(nStores);
    for (let sIdx = 0; sIdx < nStores; sIdx++) {
      if (spikeWindows.has(`${sIdx}:${t}`)) {
        spikeSkusByStore[sIdx] = new Set(rng.choiceWithoutReplacement(skuIndices, 12));
      } else {
        spikeSkusByStore[sIdx] = null;
      }
    }

    for (let sIdx = 0; sIdx < nStores; sIdx++) {
      const store = stores[sIdx];
      const spikeSet = spikeSkusByStore[sIdx];

      for (let pIdx = 0; pIdx < nSkus; pIdx++) {
        const prod = products[pIdx];
        const opening = currentStock[sIdx][pIdx];
        const reorderThresh = Math.max(8, Math.floor(baseDemMatrix[sIdx][pIdx] * 2.3));
        let received = opening < reorderThresh
          ? Math.max(10, Math.floor(baseDemMatrix[sIdx][pIdx] * rng.uniform(4.0, 6.0)))
          : 0;

        if (received > 0) {
          batchExpiryRem[sIdx][pIdx] = prod.shelf_life_days;
        } else {
          batchExpiryRem[sIdx][pIdx] = Math.max(-2, batchExpiryRem[sIdx][pIdx] - 1);
        }

        const isSpike = spikeSet !== null && spikeSet.has(pIdx);
        const demMult = isSpike ? weekendMult * rng.uniform(2.3, 3.6) : weekendMult;
        let available = opening + received;
        const rawDem = rng.poisson(Math.min(180.0, Math.max(0.5, baseDemMatrix[sIdx][pIdx] * demMult)));

        if (isSpike && rawDem > available) {
          received += (rawDem - available) + 12;
          available = opening + received;
        }

        const sold = Math.min(available, rawDem);
        let returned = rng.binomial(Math.min(sold, 4), 0.025);
        const dmgProb = 0.04 + (prod.perishable ? 0.05 : 0.0);
        let damaged = rng.rand() < dmgProb ? Math.min(Math.max(0, available - sold), rng.randInt(1, 3)) : 0;
        let adj = damaged;

        const normalNoise = rng.poisson(baselineDailyRate[sIdx][pIdx]);
        let discrepancy = normalNoise > 0 && rng.rand() < 0.22 ? -Math.min(normalNoise, 1) : normalNoise;

        const rShift = rng.rand();
        const shiftIdx = rShift < 0.42 ? 0 : rShift < 0.80 ? 1 : 2;

        let scenarioLabel = "Normal variation";
        let scenarioDetail = isSpike ? "Sudden demand spike (normal accuracy)" : "Normal inventory movement";

        const remStock = available - sold - adj;
        if (remStock >= 4) {
          const misKey = `${sIdx}:${pIdx}:${t}`;
          if (mislabelEvents.has(misKey)) {
            let mQty = mislabelEvents.get(misKey);
            if (mQty > 0) mQty = Math.min(mQty, remStock - 1);
            discrepancy = mQty;
            returned += rng.randInt(1, 4);
            scenarioLabel = "Mislabeling";
            scenarioDetail = "Product mislabeling / SKU scan swap";
          } else if (prod.perishable && batchExpiryRem[sIdx][pIdx] <= 2 && rng.rand() < 0.28) {
            const spoilQty = Math.min(remStock - 1, rng.randInt(4, 15));
            if (spoilQty >= 3) {
              discrepancy = spoilQty;
              damaged += rng.randInt(2, spoilQty + 1);
              scenarioLabel = "Spoilage";
              scenarioDetail = "Unadjusted spoilage / near-expiry loss";
            }
          } else if (rng.rand() < 0.0045) {
            const errMag = Math.min(remStock - 1, rng.randInt(5, 18));
            if (errMag >= 4) {
              if (rng.rand() < 0.65) {
                adj = -errMag;
                discrepancy = errMag;
              } else {
                adj += errMag;
                discrepancy = -errMag;
              }
              scenarioLabel = "Recording error";
              scenarioDetail = "Incorrect stock adjustment entry";
            }
          } else {
            const isPocket = theftPockets.has(`${sIdx}:${pIdx}`);
            let pocketProb = isPocket ? 0.095 : 0.0022;
            if (isPocket && shiftIdx === 2) pocketProb *= 1.35;
            if (rng.rand() < pocketProb) {
              const missQty = Math.min(remStock - 1, rng.randInt(2, 13));
              if (missQty >= 2) {
                discrepancy = missQty;
                damaged = 0;
                adj = 0;
                scenarioLabel = "Theft-like unexplained discrepancy";
                scenarioDetail = !isPocket && rng.rand() < 0.5 ? "Unusual inventory movement" : "Unexplained missing inventory";
              }
            }
          }
        }

        const expectedClosing = available - sold - adj;
        const physicalClosing = Math.max(0, expectedClosing - discrepancy);
        currentStock[sIdx][pIdx] = physicalClosing;

        const expiryDate = addDaysIso(dateStr, batchExpiryRem[sIdx][pIdx]);
        const shift = SHIFTS[shiftIdx];

        records.push({
          transaction_id: `TXN-${String(txnCounter++).padStart(7, "0")}`,
          date: dateStr,
          store_id: store.store_id,
          store_name: store.store_name,
          product_id: prod.product_id,
          product_name: prod.product_name,
          category: prod.category,
          opening_stock: opening,
          stock_received: received,
          units_sold: sold,
          expected_closing_stock: expectedClosing,
          physical_closing_stock: physicalClosing,
          stock_adjustment: adj,
          unit_cost: prod.unit_cost,
          selling_price: prod.selling_price,
          supplier_id: prod.supplier_id,
          shift_id: shift.shift_id,
          shift_name: shift.shift_name,
          expiry_date: expiryDate,
          damaged_quantity: damaged,
          returned_quantity: returned,
          location: store.location,
          scenario_label: scenarioLabel,
          scenario_detail: scenarioDetail,
          is_anomaly_gt: scenarioLabel !== "Normal variation" ? 1 : 0,
        });
      }
    }
  }

  const summary = validateRecords(records);

  if (persistJson) {
    writeJson(FILES.STORES, stores, true);
    writeJson(FILES.PRODUCTS, products, true);
    writeJson(FILES.SHIFTS, SHIFTS, true);
    await writeJsonArrayStream(FILES.RAW_INVENTORY, records);
  }

  return { records, stores, products, shifts: SHIFTS, summary };
}

function validateRecords(records) {
  let posDisc = 0;
  let negDisc = 0;
  let totalLoss = 0;
  const storeSet = new Set();
  const prodSet = new Set();
  const catSet = new Set();
  const scenCounts = {};

  for (const r of records) {
    const exp = r.opening_stock + r.stock_received - r.units_sold - r.stock_adjustment;
    if (exp !== r.expected_closing_stock) {
      throw new Error(`Accounting mismatch on ${r.transaction_id}`);
    }
    if (r.physical_closing_stock < 0) {
      throw new Error(`Negative physical stock on ${r.transaction_id}`);
    }
    if (!SCENARIO_LABELS.includes(r.scenario_label)) {
      throw new Error(`Unknown scenario label: ${r.scenario_label}`);
    }
    const disc = r.expected_closing_stock - r.physical_closing_stock;
    if (disc > 0) {
      posDisc += disc;
      totalLoss += disc * r.unit_cost;
    } else if (disc < 0) {
      negDisc += -disc;
    }
    storeSet.add(r.store_id);
    prodSet.add(r.product_id);
    catSet.add(r.category);
    scenCounts[r.scenario_label] = (scenCounts[r.scenario_label] || 0) + 1;
  }

  return {
    rows: records.length,
    stores: storeSet.size,
    products: prodSet.size,
    categories: catSet.size,
    total_positive_discrepancy_units: posDisc,
    total_negative_discrepancy_units: negDisc,
    total_estimated_loss: Math.round(totalLoss * 100) / 100,
    scenario_counts: scenCounts,
  };
}

if (require.main === module) {
  generateRetailDataset()
    .then(({ summary }) => {
      console.log("Generated & persisted JSON retail dataset:");
      console.log(JSON.stringify(summary, null, 2));
    })
    .catch((err) => {
      console.error(err);
      process.exit(1);
    });
}

module.exports = {
  STORES_CATALOG,
  SHIFTS,
  generateRetailDataset,
  validateRecords,
};
