/**
 * Phase 4A: Comparative Baseline Models in Pure JavaScript.
 *   1. RuleBasedDetector: Static ERP threshold heuristic.
 *   2. IsolationForestBaseline: Unsupervised ensemble of binary isolation trees
 *      operating on standardized operational inventory features.
 */

const { ISOLATION_FOREST_CONFIG } = require("./config");
const { createRng } = require("./mathUtils");

const BASELINE_FEATURES = [
  "positive_discrepancy",
  "negative_discrepancy",
  "shrinkage_pct",
  "units_sold",
  "stock_adjustment",
  "damaged_quantity",
  "returned_quantity",
  "days_to_expiry",
  "unadjusted_damage_gap",
  "adjustment_ratio",
  "demand_zscore",
  "unit_cost",
];

function cFactor(n) {
  if (n <= 1) return 0;
  if (n === 2) return 1;
  return 2.0 * (Math.log(n - 1) + 0.5772156649) - (2.0 * (n - 1)) / n;
}

class RuleBasedDetector {
  constructor({ minAbsUnits = 4, minShrinkagePct = 6.0 } = {}) {
    this.minAbsUnits = minAbsUnits;
    this.minShrinkagePct = minShrinkagePct;
  }

  scoreRecords(records) {
    for (let i = 0; i < records.length; i++) {
      const r = records[i];
      const pred = r.abs_discrepancy >= this.minAbsUnits || r.shrinkage_pct >= this.minShrinkagePct ? 1 : 0;
      const score = Math.max(
        r.abs_discrepancy / Math.max(1, this.minAbsUnits),
        r.shrinkage_pct / Math.max(0.1, this.minShrinkagePct)
      );
      r.rule_pred = pred;
      r.rule_score = Math.round(score * 10000) / 10000;
    }
    return records;
  }
}

class IsolationForestBaseline {
  constructor({
    nTrees = ISOLATION_FOREST_CONFIG.nTrees,
    sampleSize = ISOLATION_FOREST_CONFIG.sampleSize,
    contamination = ISOLATION_FOREST_CONFIG.contamination,
    randomState = ISOLATION_FOREST_CONFIG.randomState,
  } = {}) {
    this.nTrees = nTrees;
    this.sampleSize = sampleSize;
    this.contamination = contamination;
    this.randomState = randomState;
    this.trees = [];
    this.means = null;
    this.stds = null;
  }

  _buildTree(XSub, indices, depth, maxDepth, nCols, rng) {
    if (depth >= maxDepth || indices.length <= 1) {
      return { leaf: true, size: indices.length };
    }
    // Try up to 5 random features to find one with non-zero range
    for (let attempt = 0; attempt < 5; attempt++) {
      const feat = rng.randInt(0, nCols);
      let minV = Infinity;
      let maxV = -Infinity;
      for (let idx = 0; idx < indices.length; idx++) {
        const val = XSub[indices[idx]][feat];
        if (val < minV) minV = val;
        if (val > maxV) maxV = val;
      }
      if (maxV - minV > 1e-12) {
        const splitVal = rng.uniform(minV, maxV);
        const left = [];
        const right = [];
        for (let idx = 0; idx < indices.length; idx++) {
          const rowIdx = indices[idx];
          if (XSub[rowIdx][feat] < splitVal) left.push(rowIdx);
          else right.push(rowIdx);
        }
        return {
          leaf: false,
          feat,
          splitVal,
          left: this._buildTree(XSub, left, depth + 1, maxDepth, nCols, rng),
          right: this._buildTree(XSub, right, depth + 1, maxDepth, nCols, rng),
        };
      }
    }
    return { leaf: true, size: indices.length };
  }

  _pathLength(node, rowVec, depth) {
    let cur = node;
    let d = depth;
    while (!cur.leaf) {
      cur = rowVec[cur.feat] < cur.splitVal ? cur.left : cur.right;
      d++;
    }
    return d + cFactor(cur.size);
  }

  fit(records) {
    const nRows = records.length;
    const nCols = BASELINE_FEATURES.length;
    const means = new Float64Array(nCols);
    const stds = new Float64Array(nCols);

    for (let i = 0; i < nRows; i++) {
      const r = records[i];
      for (let c = 0; c < nCols; c++) {
        means[c] += r[BASELINE_FEATURES[c]];
      }
    }
    for (let c = 0; c < nCols; c++) means[c] /= nRows;

    for (let i = 0; i < nRows; i++) {
      const r = records[i];
      for (let c = 0; c < nCols; c++) {
        const diff = r[BASELINE_FEATURES[c]] - means[c];
        stds[c] += diff * diff;
      }
    }
    for (let c = 0; c < nCols; c++) {
      stds[c] = Math.max(1e-6, Math.sqrt(stds[c] / nRows));
    }

    this.means = means;
    this.stds = stds;

    const rng = createRng(this.randomState);
    const psi = Math.min(this.sampleSize, nRows);
    const maxDepth = Math.ceil(Math.log2(Math.max(2, psi)));
    this.trees = [];

    for (let t = 0; t < this.nTrees; t++) {
      const XSub = new Array(psi);
      const indices = new Array(psi);
      for (let s = 0; s < psi; s++) {
        const rIdx = rng.randInt(0, nRows);
        const r = records[rIdx];
        const vec = new Float64Array(nCols);
        for (let c = 0; c < nCols; c++) {
          vec[c] = (r[BASELINE_FEATURES[c]] - means[c]) / stds[c];
        }
        XSub[s] = vec;
        indices[s] = s;
      }
      this.trees.push(this._buildTree(XSub, indices, 0, maxDepth, nCols, rng));
    }
    return this;
  }

  scoreRecords(records) {
    const nRows = records.length;
    const nCols = BASELINE_FEATURES.length;
    const cPsi = cFactor(Math.min(this.sampleSize, nRows));
    const scores = new Float64Array(nRows);
    const rowVec = new Float64Array(nCols);

    for (let i = 0; i < nRows; i++) {
      const r = records[i];
      for (let c = 0; c < nCols; c++) {
        rowVec[c] = (r[BASELINE_FEATURES[c]] - this.means[c]) / this.stds[c];
      }
      let sumLen = 0;
      for (let t = 0; t < this.nTrees; t++) {
        sumLen += this._pathLength(this.trees[t], rowVec, 0);
      }
      const avgLen = sumLen / this.nTrees;
      const anomScore = Math.pow(2.0, -avgLen / Math.max(1e-6, cPsi));
      scores[i] = anomScore;
      r.iforest_score = Math.round(anomScore * 10000) / 10000;
    }

    // Determine cutoff at (1 - contamination) quantile
    const sortedScores = Float64Array.from(scores).sort();
    const cutoffIdx = Math.min(nRows - 1, Math.max(0, Math.floor((1.0 - this.contamination) * nRows)));
    const cutoff = sortedScores[cutoffIdx];

    for (let i = 0; i < nRows; i++) {
      records[i].iforest_pred = scores[i] >= cutoff ? 1 : 0;
    }
    return records;
  }
}

module.exports = {
  BASELINE_FEATURES,
  RuleBasedDetector,
  IsolationForestBaseline,
};
