const test = require("node:test");
const assert = require("node:assert/strict");

const { generateRetailDataset, validateRecords } = require("../backend/dataGenerator");
const { engineerFeaturesAndMatrices } = require("../backend/featureEngineering");
const { LowRankPoissonModel, classifySeverity } = require("../backend/poissonModel");
const { computePoissonDevianceResidualScalar, createRng } = require("../backend/mathUtils");
const { runFullPipeline } = require("../backend/runPipeline");
const { app } = require("../server");

test("generateRetailDataset creates valid schema and accounting identities", async () => {
  const { records, stores, products, summary } = await generateRetailDataset({
    numDays: 14,
    seed: 123,
    persistJson: false,
  });
  assert.equal(stores.length, 12);
  assert.equal(products.length, 100);
  assert.equal(records.length, 12 * 100 * 14);
  assert.equal(summary.categories, 10);
  const val = validateRecords(records);
  assert.equal(val.rows, records.length);
});

test("LowRankPoissonModel guarantees strictly positive rates and isolates injected spike", () => {
  const rng = createRng(7);
  const nS = 8;
  const nP = 25;
  const u = Array.from({ length: nS }, () => [rng.normal(0, 0.25), rng.normal(0, 0.25)]);
  const v = Array.from({ length: nP }, () => [rng.normal(0, 0.25), rng.normal(0, 0.25)]);
  const Y = Array.from({ length: nS }, (_, i) =>
    Float64Array.from({ length: nP }, (_, j) =>
      rng.poisson(Math.exp(1.8 + u[i][0] * v[j][0] + u[i][1] * v[j][1]))
    )
  );
  Y[2][10] += 45;

  const model = new LowRankPoissonModel({ rank: 2, l2Reg: 0.05, randomState: 7 }).fit(Y);
  const exp = model.expectedMatrix;

  let maxDev = -Infinity;
  let maxCell = [-1, -1];
  for (let i = 0; i < nS; i++) {
    for (let j = 0; j < nP; j++) {
      assert.ok(exp[i][j] > 0, "Expected Poisson rate must be strictly positive");
      const dev = computePoissonDevianceResidualScalar(Y[i][j], exp[i][j]);
      if (dev > maxDev) {
        maxDev = dev;
        maxCell = [i, j];
      }
    }
  }
  assert.deepEqual(maxCell, [2, 10]);
  assert.ok(maxDev > 4.0);
  assert.equal(classifySeverity(4.5), "Critical Risk");
});

test("End-to-end JS pipeline handles feature engineering, attribution, and recommendations", async () => {
  const { records } = await generateRetailDataset({ numDays: 18, seed: 55, persistJson: false });
  const { matrices } = engineerFeaturesAndMatrices(records);
  assert.equal(matrices.countMatrix.length, 12);
  assert.equal(matrices.countMatrix[0].length, 100);

  const out = await runFullPipeline({ persist: false, rawRecordsOverride: records });
  assert.equal(out.metadata.storage_backend, "json_file");
  assert.equal(out.cellMatrix.length, 1200);
  assert.equal(out.evaluation.comparison.length, 3);
  assert.ok(out.recommendations.length >= 5);
  assert.equal(out.attribution.storeAttribution.length, 12);
});

test("Express REST API serves all JSON-backed endpoints cleanly", async () => {
  const server = app.listen(0);
  const port = server.address().port;
  try {
    const base = `http://127.0.0.1:${port}`;
    for (const path of [
      "/api/health",
      "/api/overview",
      "/api/anomalies",
      "/api/attribution",
      "/api/high-risk",
      "/api/model-performance",
      "/api/recommendations",
    ]) {
      const res = await fetch(`${base}${path}`);
      assert.equal(res.status, 200, `${path} returned ${res.status}`);
      const body = await res.json();
      assert.ok(body && typeof body === "object");
    }
    const csvRes = await fetch(`${base}/api/anomalies/export`);
    assert.equal(csvRes.status, 200);
    const csvText = await csvRes.text();
    assert.ok(csvText.startsWith("transaction_id,date,store_id"));
  } finally {
    server.close();
  }
});
