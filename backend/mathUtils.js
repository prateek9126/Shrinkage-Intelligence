/**
 * Mathematical & Statistical Utilities for Pure-JS Poisson Modelling.
 * Includes seeded PRNG, Poisson/Normal samplers, log-gamma, exact Poisson
 * survival probabilities P(Pois(lambda) >= k), and standard normal inverse CDF.
 */

function createRng(seed = 42) {
  let state = seed >>> 0;
  function rand() {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }

  function randInt(low, highExclusive) {
    return low + Math.floor(rand() * (highExclusive - low));
  }

  function uniform(low = 0, high = 1) {
    return low + rand() * (high - low);
  }

  function normal(mean = 0, std = 1) {
    let u1 = 0;
    let u2 = 0;
    while (u1 <= 1e-12) u1 = rand();
    u2 = rand();
    const z = Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
    return mean + std * z;
  }

  function poisson(lambda) {
    if (lambda <= 0) return 0;
    if (lambda < 30) {
      const L = Math.exp(-lambda);
      let k = 0;
      let p = 1.0;
      do {
        k++;
        p *= rand();
      } while (p > L);
      return k - 1;
    }
    // Normal approximation with continuity guard for large lambda
    const val = Math.round(normal(lambda, Math.sqrt(lambda)));
    return Math.max(0, val);
  }

  function binomial(n, p) {
    let c = 0;
    for (let i = 0; i < n; i++) {
      if (rand() < p) c++;
    }
    return c;
  }

  function choiceWithoutReplacement(arr, k) {
    const copy = arr.slice();
    const out = [];
    const n = Math.min(k, copy.length);
    for (let i = 0; i < n; i++) {
      const idx = randInt(i, copy.length);
      const tmp = copy[i];
      copy[i] = copy[idx];
      copy[idx] = tmp;
      out.push(copy[i]);
    }
    return out;
  }

  return { rand, randInt, uniform, normal, poisson, binomial, choiceWithoutReplacement };
}

function logGamma(z) {
  const cof = [
    76.18009172947146, -86.50532032941677, 24.01409824083091,
    -1.231739572450155, 0.001208650973866179, -0.000005395239384953,
  ];
  let x = z;
  let y = z;
  let tmp = x + 5.5;
  tmp -= (x + 0.5) * Math.log(tmp);
  let ser = 1.000000000190015;
  for (let j = 0; j < 6; j++) {
    y += 1;
    ser += cof[j] / y;
  }
  return -tmp + Math.log((2.5066282746310005 * ser) / x);
}

/**
 * Regularized lower incomplete gamma P(a, x) for Poisson CDF:
 * P(Pois(lambda) <= k) = Q(k + 1, lambda) = 1 - P(k + 1, lambda).
 */
function regularizedGammaP(a, x) {
  if (x <= 0) return 0.0;
  if (x < a + 1.0) {
    // Series representation
    let ap = a;
    let sum = 1.0 / a;
    let del = sum;
    for (let n = 1; n <= 200; n++) {
      ap += 1.0;
      del *= x / ap;
      sum += del;
      if (Math.abs(del) < Math.abs(sum) * 1e-12) break;
    }
    return Math.min(1.0, Math.max(0.0, sum * Math.exp(-x + a * Math.log(x) - logGamma(a))));
  }
  // Continued fraction representation for Q(a, x) = 1 - P(a, x)
  const FPMIN = 1e-300;
  let b = x + 1.0 - a;
  let c = 1.0 / FPMIN;
  let d = 1.0 / b;
  let h = d;
  for (let i = 1; i <= 200; i++) {
    const an = -i * (i - a);
    b += 2.0;
    d = an * d + b;
    if (Math.abs(d) < FPMIN) d = FPMIN;
    c = b + an / c;
    if (Math.abs(c) < FPMIN) c = FPMIN;
    d = 1.0 / d;
    const del = d * c;
    h *= del;
    if (Math.abs(del - 1.0) < 1e-12) break;
  }
  const q = Math.min(1.0, Math.max(0.0, Math.exp(-x + a * Math.log(x) - logGamma(a)) * h));
  return 1.0 - q;
}

/**
 * Exact Poisson survival function P(Pois(lambda) >= k) = P(k, lambda).
 */
function poissonSfAtLeast(k, lambda) {
  if (k <= 0) return 1.0;
  const lam = Math.max(lambda, 1e-9);
  return regularizedGammaP(Math.ceil(k), lam);
}

/**
 * Exact Poisson CDF P(Pois(lambda) <= k) = 1 - P(k + 1, lambda).
 */
function poissonCdf(k, lambda) {
  if (k < 0) return 0.0;
  const lam = Math.max(lambda, 1e-9);
  return 1.0 - regularizedGammaP(Math.floor(k) + 1, lam);
}

/**
 * Acklam's inverse standard normal survival function: returns z such that P(Z >= z) = p.
 */
function normIsf(p) {
  const q = Math.min(1.0 - 1e-12, Math.max(1e-12, p));
  // Compute Phi^{-1}(1 - q)
  const prob = 1.0 - q;
  const a = [
    -3.969683028665376e1, 2.209460984245205e2, -2.759285104469687e2,
    1.383577518672690e2, -3.066479806614716e1, 2.506628277459239e0,
  ];
  const b = [
    -5.447609879822406e1, 1.615858368580409e2, -1.556989798598866e2,
    6.680131188771972e1, -1.328068155288572e1,
  ];
  const c = [
    -7.784894002430293e-3, -3.223964580411365e-1, -2.400758277161838e0,
    -2.549732539343734e0, 4.374664141464968e0, 2.938163982698783e0,
  ];
  const d = [
    7.784695709041462e-3, 3.224671290700398e-1, 2.445134137142996e0, 3.754408661907416e0,
  ];
  const pLow = 0.02425;
  const pHigh = 1.0 - pLow;

  if (prob < pLow) {
    const t = Math.sqrt(-2.0 * Math.log(prob));
    return (
      (((((c[0] * t + c[1]) * t + c[2]) * t + c[3]) * t + c[4]) * t + c[5]) /
      ((((d[0] * t + d[1]) * t + d[2]) * t + d[3]) * t + 1.0)
    );
  }
  if (prob <= pHigh) {
    const t = prob - 0.5;
    const r = t * t;
    return (
      ((((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * t) /
      (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
    );
  }
  const t = Math.sqrt(-2.0 * Math.log(1.0 - prob));
  return -(
    (((((c[0] * t + c[1]) * t + c[2]) * t + c[3]) * t + c[4]) * t + c[5]) /
    ((((d[0] * t + d[1]) * t + d[2]) * t + d[3]) * t + 1.0)
  );
}

function computePoissonDevianceResidualScalar(y, mu) {
  const safeMu = Math.max(mu, 1e-9);
  const term = y > 0 ? y * Math.log(Math.max(y, 1e-9) / safeMu) : 0.0;
  const devSq = Math.max(0.0, 2.0 * (term - (y - safeMu)));
  return Math.sign(y - safeMu) * Math.sqrt(devSq);
}

function computeExactPoissonZScalar(y, mu) {
  const safeMu = Math.max(mu, 1e-9);
  if (y > safeMu) {
    const pRight = poissonSfAtLeast(Math.ceil(y), safeMu);
    return Math.max(0.0, normIsf(pRight));
  }
  if (y < safeMu) {
    const pLeft = poissonCdf(Math.floor(y), safeMu);
    return -Math.max(0.0, normIsf(pLeft));
  }
  return 0.0;
}

module.exports = {
  createRng,
  poissonSfAtLeast,
  poissonCdf,
  normIsf,
  computePoissonDevianceResidualScalar,
  computeExactPoissonZScalar,
};
