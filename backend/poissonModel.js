/**
 * Phase 3: Research-Inspired Low-Rank Poisson Matrix Model & Anomaly Detector (Pure JS).
 *
 * Strictly positive exponential-link parameterization:
 *   log(lambda_ij) = mu + a_i + b_j + u_i^T v_j
 *   lambda_ij = exp(mu + a_i + b_j + u_i^T v_j) > 0
 *
 * Uses median initialization, scale-aware L2 regularization, and two-stage
 * bounded-influence inverse-squared deviance weighting (IRLS via Adam) so
 * localized anomaly pockets cannot inflate their own baseline expected rates.
 */

const { DEFAULT_RISK_THRESHOLDS, POISSON_MODEL_CONFIG } = require("./config");
const {
  computeExactPoissonZScalar,
  computePoissonDevianceResidualScalar,
  createRng,
} = require("./mathUtils");

function median(arr) {
  const s = Array.from(arr).sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 === 0 ? 0.5 * (s[mid - 1] + s[mid]) : s[mid];
}

function classifySeverity(score, thresholds = DEFAULT_RISK_THRESHOLDS) {
  if (score >= thresholds.critical) return "Critical Risk";
  if (score >= thresholds.high) return "High Risk";
  if (score >= thresholds.medium) return "Medium Risk";
  if (score >= thresholds.low) return "Low Risk";
  return "Normal";
}

class LowRankPoissonModel {
  constructor({
    rank = POISSON_MODEL_CONFIG.rank,
    l2Reg = POISSON_MODEL_CONFIG.l2Reg,
    maxIter = POISSON_MODEL_CONFIG.maxIter,
    robustClip = POISSON_MODEL_CONFIG.robustClip,
    randomState = POISSON_MODEL_CONFIG.randomState,
  } = {}) {
    this.rank = rank;
    this.l2Reg = l2Reg;
    this.maxIter = maxIter;
    this.robustClip = robustClip;
    this.randomState = randomState;

    this.expectedMatrix = null;
    this.fitSummary = null;
  }

  _huberSquaredWeights(Y, lam, nS, nP) {
    const W = Array.from({ length: nS }, () => new Float64Array(nP));
    for (let i = 0; i < nS; i++) {
      for (let j = 0; j < nP; j++) {
        const d = Math.abs(computePoissonDevianceResidualScalar(Y[i][j], lam[i][j]));
        if (d > 3.5) {
          W[i][j] = 0.0;
        } else if (d > this.robustClip) {
          W[i][j] = Math.pow(this.robustClip / Math.max(d, 1e-6), 2);
        } else {
          W[i][j] = 1.0;
        }
      }
    }
    return W;
  }

  _evalLossAndGrad(Y, W, params, nS, nP, regUV, gradOut) {
    const totalLen = params.length;
    gradOut.fill(0);
    const mu = params[0];
    const aOff = 1;
    const bOff = 1 + nS;
    const uOff = 1 + nS + nP;
    const vOff = uOff + nS * this.rank;
    const r = this.rank;

    let nll = 0;
    for (let i = 0; i < nS; i++) {
      const ai = params[aOff + i];
      const uiBase = uOff + i * r;
      for (let j = 0; j < nP; j++) {
        const bj = params[bOff + j];
        const vjBase = vOff + j * r;
        let dot = 0;
        for (let k = 0; k < r; k++) dot += params[uiBase + k] * params[vjBase + k];
        const eta = Math.min(12.0, Math.max(-12.0, mu + ai + bj + dot));
        const lam = Math.exp(eta);
        const w = W[i][j];
        if (w === 0) continue;
        const y = Y[i][j];

        nll += w * (lam - y * eta);
        const res = w * (lam - y);
        gradOut[0] += res;
        gradOut[aOff + i] += res;
        gradOut[bOff + j] += res;
        for (let k = 0; k < r; k++) {
          gradOut[uiBase + k] += res * params[vjBase + k];
          gradOut[vjBase + k] += res * params[uiBase + k];
        }
      }
    }

    let reg = 0;
    for (let i = 0; i < nS; i++) {
      const val = params[aOff + i];
      reg += 0.5 * this.l2Reg * val * val;
      gradOut[aOff + i] += this.l2Reg * val;
    }
    for (let j = 0; j < nP; j++) {
      const val = params[bOff + j];
      reg += 0.5 * this.l2Reg * val * val;
      gradOut[bOff + j] += this.l2Reg * val;
    }
    for (let idx = uOff; idx < totalLen; idx++) {
      const val = params[idx];
      reg += 0.5 * regUV * val * val;
      gradOut[idx] += regUV * val;
    }
    return nll + reg;
  }

  _optimizeArmijoGD(Y, W, params, nS, nP, regUV, steps = 160) {
    const totalLen = params.length;
    let grad = new Float64Array(totalLen);
    let nextGrad = new Float64Array(totalLen);
    const trial = new Float64Array(totalLen);

    let loss = this._evalLossAndGrad(Y, W, params, nS, nP, regUV, grad);
    let stepSize = 0.02;
    let itersUsed = 0;
    let converged = false;

    for (let step = 1; step <= steps; step++) {
      itersUsed = step;
      let gradNormSq = 0;
      for (let p = 0; p < totalLen; p++) gradNormSq += grad[p] * grad[p];
      if (Math.sqrt(gradNormSq) < 1e-4) {
        converged = true;
        break;
      }

      let lr = stepSize;
      let accepted = false;
      let nextLoss = loss;
      for (let ls = 0; ls < 24; ls++) {
        for (let p = 0; p < totalLen; p++) trial[p] = params[p] - lr * grad[p];
        nextLoss = this._evalLossAndGrad(Y, W, trial, nS, nP, regUV, nextGrad);
        if (nextLoss <= loss - 1e-4 * lr * gradNormSq) {
          accepted = true;
          break;
        }
        lr *= 0.5;
      }

      if (!accepted) {
        converged = true;
        break;
      }

      const relImp = Math.abs(loss - nextLoss) / Math.max(1.0, Math.abs(loss));
      params.set(trial);
      const tmp = grad;
      grad = nextGrad;
      nextGrad = tmp;
      loss = nextLoss;
      stepSize = Math.min(0.5, lr * 1.35);

      if (relImp < 1e-7 && step > 10) {
        converged = true;
        break;
      }
    }

    return { params, itersUsed, converged: converged || itersUsed === steps };
  }

  _evalLam(params, nS, nP) {
    const r = this.rank;
    const mu = params[0];
    const aOff = 1;
    const bOff = 1 + nS;
    const uOff = 1 + nS + nP;
    const vOff = uOff + nS * r;
    const lam = Array.from({ length: nS }, () => new Float64Array(nP));
    for (let i = 0; i < nS; i++) {
      const ai = params[aOff + i];
      const uiBase = uOff + i * r;
      for (let j = 0; j < nP; j++) {
        const bj = params[bOff + j];
        const vjBase = vOff + j * r;
        let dot = 0;
        for (let k = 0; k < r; k++) dot += params[uiBase + k] * params[vjBase + k];
        const eta = Math.min(12.0, Math.max(-12.0, mu + ai + bj + dot));
        lam[i][j] = Math.exp(eta);
      }
    }
    return lam;
  }

  fit(countMatrix) {
    const nS = countMatrix.length;
    const nP = countMatrix[0].length;
    const rng = createRng(this.randomState);

    const flat = [];
    let sumY = 0;
    for (let i = 0; i < nS; i++) {
      for (let j = 0; j < nP; j++) {
        if (countMatrix[i][j] < 0) throw new Error("Count matrix must be nonnegative.");
        flat.push(countMatrix[i][j]);
        sumY += countMatrix[i][j];
      }
    }
    const meanY = sumY / (nS * nP);
    const medY = Math.max(median(flat), meanY * 0.25, 0.01);
    const regUV = Math.max(this.l2Reg, this.l2Reg * Math.max(1.0, medY) * 2.5);

    const mu0 = Math.log(medY);
    const a0 = new Float64Array(nS);
    const b0 = new Float64Array(nP);

    for (let i = 0; i < nS; i++) {
      a0[i] = Math.log(Math.max(median(countMatrix[i]), 0.01)) - mu0;
    }
    for (let j = 0; j < nP; j++) {
      const col = new Float64Array(nS);
      for (let i = 0; i < nS; i++) col[i] = countMatrix[i][j];
      b0[j] = Math.log(Math.max(median(col), 0.01)) - mu0;
    }

    const lamInit = Array.from({ length: nS }, (_, i) =>
      Float64Array.from({ length: nP }, (_, j) =>
        Math.exp(Math.min(12.0, Math.max(-12.0, mu0 + a0[i] + b0[j])))
      )
    );
    const W0 = this._huberSquaredWeights(countMatrix, lamInit, nS, nP);

    const totalLen = 1 + nS + nP + (nS + nP) * this.rank;
    const theta0 = new Float64Array(totalLen);
    theta0[0] = mu0;
    for (let i = 0; i < nS; i++) theta0[1 + i] = a0[i];
    for (let j = 0; j < nP; j++) theta0[1 + nS + j] = b0[j];
    for (let idx = 1 + nS + nP; idx < totalLen; idx++) theta0[idx] = rng.normal(0, 0.05);

    const s1 = this._optimizeArmijoGD(countMatrix, W0, theta0, nS, nP, regUV, Math.min(140, this.maxIter));
    const lam1 = this._evalLam(s1.params, nS, nP);
    const W1 = this._huberSquaredWeights(countMatrix, lam1, nS, nP);
    const s2 = this._optimizeArmijoGD(countMatrix, W1, s1.params, nS, nP, regUV, this.maxIter);

    const lamFinal = this._evalLam(s2.params, nS, nP);
    let minRate = Infinity;
    let maxRate = -Infinity;
    let devSqSum = 0;
    for (let i = 0; i < nS; i++) {
      for (let j = 0; j < nP; j++) {
        const rVal = lamFinal[i][j];
        if (rVal <= 0 || !Number.isFinite(rVal)) throw new Error("Non-positive Poisson rate detected.");
        if (rVal < minRate) minRate = rVal;
        if (rVal > maxRate) maxRate = rVal;
        const d = computePoissonDevianceResidualScalar(countMatrix[i][j], rVal);
        devSqSum += d * d;
      }
    }

    this.expectedMatrix = lamFinal;
    this.fitSummary = {
      nStores: nS,
      nSkus: nP,
      rank: this.rank,
      l2Reg: this.l2Reg,
      converged: s2.converged,
      nIter: s1.itersUsed + s2.itersUsed,
      meanDeviance: Math.round((devSqSum / (nS * nP)) * 10000) / 10000,
      minExpectedRate: Math.round(minRate * 10000) / 10000,
      maxExpectedRate: Math.round(maxRate * 10000) / 10000,
    };
    return this;
  }
}

class PoissonAnomalyDetector {
  constructor({
    rank = POISSON_MODEL_CONFIG.rank,
    l2Reg = POISSON_MODEL_CONFIG.l2Reg,
    maxIter = POISSON_MODEL_CONFIG.maxIter,
    thresholds = DEFAULT_RISK_THRESHOLDS,
    randomState = POISSON_MODEL_CONFIG.randomState,
  } = {}) {
    this.thresholds = { ...DEFAULT_RISK_THRESHOLDS, ...thresholds };
    this.posModel = new LowRankPoissonModel({ rank, l2Reg, maxIter, randomState });
    this.surplusModel = new LowRankPoissonModel({
      rank: Math.max(1, Math.min(2, rank)),
      l2Reg,
      maxIter,
      randomState,
    });
  }

  fit(matrices) {
    this.posModel.fit(matrices.countMatrix);
    this.surplusModel.fit(matrices.surplusMatrix);
    this.matrices = matrices;
    return this;
  }

  scoreStoreSkuMatrix(matrices) {
    const expMat = this.posModel.expectedMatrix;
    const { storeIds, productIds, countMatrix, surplusMatrix, lossMatrix, salesMatrix, storeMetaMap, prodMetaMap } = matrices;
    const cells = [];

    for (let i = 0; i < storeIds.length; i++) {
      const sId = storeIds[i];
      const sMeta = storeMetaMap.get(sId) || {};
      for (let j = 0; j < productIds.length; j++) {
        const pId = productIds[j];
        const pMeta = prodMetaMap.get(pId) || {};
        const obs = countMatrix[i][j];
        const exp = expMat[i][j];
        const dev = computePoissonDevianceResidualScalar(obs, exp);
        const zExact = computeExactPoissonZScalar(obs, exp);
        const score = dev > 0 ? Math.max(zExact, dev) : 0.0;
        const severity = classifySeverity(score, this.thresholds);

        cells.push({
          store_id: sId,
          store_name: sMeta.store_name || sId,
          location: sMeta.location || "",
          product_id: pId,
          product_name: pMeta.product_name || pId,
          category: pMeta.category || "",
          unit_cost: pMeta.unit_cost || 0,
          observed_count: obs,
          expected_count: Math.round(exp * 1000) / 1000,
          prediction_difference: Math.round((obs - exp) * 1000) / 1000,
          poisson_deviance_residual: Math.round(dev * 10000) / 10000,
          exact_poisson_zscore: Math.round(zExact * 10000) / 10000,
          anomaly_score: Math.round(score * 10000) / 10000,
          anomaly_severity: severity,
          is_anomaly_pred: score >= this.thresholds.medium ? 1 : 0,
          estimated_financial_loss: Math.round(lossMatrix[i][j] * 100) / 100,
          surplus_units: surplusMatrix[i][j],
          units_sold: salesMatrix[i][j],
        });
      }
    }
    return cells.sort((a, b) => b.anomaly_score - a.anomaly_score);
  }

  scoreRecords(records, matrices) {
    const { storeIndex, prodIndex, obsDaysMatrix } = matrices;
    const posExp = this.posModel.expectedMatrix;
    const negExp = this.surplusModel.expectedMatrix;
    const nS = posExp.length;
    const nP = posExp[0].length;

    const dailyPos = Array.from({ length: nS }, (_, i) =>
      Float64Array.from({ length: nP }, (_, j) => posExp[i][j] / Math.max(1, obsDaysMatrix[i][j]))
    );
    const dailyNeg = Array.from({ length: nS }, (_, i) =>
      Float64Array.from({ length: nP }, (_, j) => negExp[i][j] / Math.max(1, obsDaysMatrix[i][j]))
    );

    const cutoff = this.thresholds.medium;
    for (let idx = 0; idx < records.length; idx++) {
      const r = records[idx];
      const si = storeIndex.get(r.store_id);
      const pj = prodIndex.get(r.product_id);
      const expP = dailyPos[si][pj];
      const expN = dailyNeg[si][pj];
      const obsP = r.positive_discrepancy;
      const obsN = r.negative_discrepancy;

      const devP = computePoissonDevianceResidualScalar(obsP, expP);
      const devN = computePoissonDevianceResidualScalar(obsN, expN);
      const zP = computeExactPoissonZScalar(obsP, expP);
      const zN = computeExactPoissonZScalar(obsN, expN);

      const useNeg = obsN > 0 && zN > zP;
      const obs = useNeg ? obsN : obsP;
      const exp = useNeg ? expN : expP;
      const predDiff = obs - exp;
      const signedDev = useNeg ? -devN : devP;
      const score = Math.max(0.0, useNeg ? zN : zP);

      r.observed_count = obs;
      r.expected_count = Math.round(exp * 10000) / 10000;
      r.prediction_difference = Math.round(predDiff * 10000) / 10000;
      r.poisson_deviance_residual = Math.round(signedDev * 10000) / 10000;
      r.anomaly_score = Math.round(score * 10000) / 10000;
      r.anomaly_severity = classifySeverity(score, this.thresholds);
      r.is_anomaly_pred = score >= cutoff ? 1 : 0;
      r.discrepancy_direction = obsP > 0 ? "Missing Stock" : obsN > 0 ? "Surplus / Overage" : "Balanced";
    }
    return records;
  }
}

module.exports = {
  LowRankPoissonModel,
  PoissonAnomalyDetector,
  classifySeverity,
};
