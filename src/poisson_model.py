"""
Phase 3A: Research-Inspired Low-Rank Poisson Matrix Model.

Inspired by Farias, Li, & Peng (2024), "Fixing Inventory Inaccuracies at Scale"
(Manufacturing & Service Operations Management, DOI: 10.1287/msom.2023.0146).

Methodology & Mathematical Formulation
------------------------------------
Models cross-sectional Store x SKU inventory discrepancy counts Y_ij >= 0 using
a strictly positive exponential-link low-rank Poisson parameterization:

    log(lambda_ij) = mu + a_i + b_j + u_i^T v_j
    lambda_ij = exp(mu + a_i + b_j + u_i^T v_j) > 0

where:
  - mu    : global log-rate intercept
  - a_i   : store-level log-rate effect (i = 1..M)
  - b_j   : SKU-level log-rate effect (j = 1..N)
  - u_i   : rank-r latent store vector
  - v_j   : rank-r latent SKU vector

This guarantees mathematically valid, strictly positive Poisson rates
(lambda_ij > 0) for every cell without negative predictions.

To prevent localized shrinkage pockets from inflating their own baseline rates,
fitting uses a two-stage robust IRLS/Huber-weighted Poisson MLE via L-BFGS-B.

Assumptions & Limitations (Documented Explicitly)
-------------------------------------------------
1. This module implements a research-inspired low-rank Poisson matrix
   model with deviance-residual anomaly scoring; it does NOT claim to reproduce
   the exact convex/non-convex optimization algorithm, sample-complexity bounds,
   or theoretical optimality guarantees of Farias, Li, & Peng (2024).
2. Assumes observed cross-sectional cells span a consistent observation window
   (or scale proportionally by observation days when projecting to daily rates).
3. Poisson variance equals the mean (Var(Y) = E[Y]); overdispersed retail
   environments may exhibit higher baseline variance than pure Poisson noise.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm, poisson


@dataclass
class LowRankPoissonFitSummary:
    """Diagnostics from fitting the LowRankPoissonModel."""

    n_stores: int
    n_skus: int
    rank: int
    l2_reg: float
    converged: bool
    n_iter: int
    mean_deviance: float
    min_expected_rate: float
    max_expected_rate: float


def compute_poisson_deviance_residual(
    observed: np.ndarray,
    expected: np.ndarray,
    eps: float = 1e-9,
) -> np.ndarray:
    """
    Compute signed Poisson deviance residuals:
        d = sign(y - mu) * sqrt(2 * (y * log(y / mu) - (y - mu)))
    where 0 * log(0) = 0.
    """
    y = np.asarray(observed, dtype=np.float64)
    mu = np.maximum(np.asarray(expected, dtype=np.float64), eps)

    # Safe y * log(y / mu) handling y == 0
    term = np.where(y > 0, y * np.log(np.maximum(y, eps) / mu), 0.0)
    deviance_sq = np.maximum(0.0, 2.0 * (term - (y - mu)))
    return np.sign(y - mu) * np.sqrt(deviance_sq)


def compute_exact_poisson_zscore(
    observed: np.ndarray,
    expected: np.ndarray,
    eps: float = 1e-9,
) -> np.ndarray:
    """
    Convert one-sided exact Poisson survival probability P(Pois(mu) >= y)
    to a standard normal Z-score for calibrated scoring across both small
    daily rates and large cross-sectional counts.
    """
    y = np.asarray(observed, dtype=np.float64)
    mu = np.maximum(np.asarray(expected, dtype=np.float64), eps)

    # Right-tail p-value for positive excess y > mu
    pos_mask = y > mu
    z_scores = np.zeros_like(y, dtype=np.float64)

    if np.any(pos_mask):
        p_right = poisson.sf(np.ceil(y[pos_mask]) - 1, mu[pos_mask])
        p_right = np.clip(p_right, 1e-12, 1.0 - 1e-12)
        z_scores[pos_mask] = np.maximum(0.0, norm.isf(p_right))

    # Left-tail z-score when y < mu
    neg_mask = y < mu
    if np.any(neg_mask):
        p_left = poisson.cdf(np.floor(y[neg_mask]), mu[neg_mask])
        p_left = np.clip(p_left, 1e-12, 1.0 - 1e-12)
        z_scores[neg_mask] = -np.maximum(0.0, norm.isf(p_left))

    return z_scores


class LowRankPoissonModel:
    """
    Nonnegative exponential-link low-rank Poisson matrix model for
    cross-sectional Store x SKU count observations.
    """

    def __init__(
        self,
        rank: int = 3,
        l2_reg: float = 0.05,
        max_iter: int = 300,
        robust_clip: float = 2.5,
        random_state: int = 42,
    ) -> None:
        if rank < 1:
            raise ValueError("rank must be >= 1")
        self.rank = rank
        self.l2_reg = l2_reg
        self.max_iter = max_iter
        self.robust_clip = robust_clip
        self.random_state = random_state

        self.store_ids_: list[str] = []
        self.product_ids_: list[str] = []
        self.mu_: float = 0.0
        self.store_effects_: Optional[np.ndarray] = None
        self.sku_effects_: Optional[np.ndarray] = None
        self.U_: Optional[np.ndarray] = None
        self.V_: Optional[np.ndarray] = None
        self.expected_matrix_: Optional[pd.DataFrame] = None
        self.fit_summary_: Optional[LowRankPoissonFitSummary] = None

    def _unpack_params(
        self, params: np.ndarray, n_stores: int, n_skus: int
    ) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        idx = 0
        mu = float(params[idx])
        idx += 1
        a = params[idx : idx + n_stores]
        idx += n_stores
        b = params[idx : idx + n_skus]
        idx += n_skus
        u_size = n_stores * self.rank
        U = params[idx : idx + u_size].reshape(n_stores, self.rank)
        idx += u_size
        V = params[idx : idx + n_skus * self.rank].reshape(n_skus, self.rank)
        return mu, a, b, U, V

    def _objective_and_grad(
        self,
        params: np.ndarray,
        Y: np.ndarray,
        weights: np.ndarray,
        reg_uv: float,
    ) -> Tuple[float, np.ndarray]:
        n_stores, n_skus = Y.shape
        mu, a, b, U, V = self._unpack_params(params, n_stores, n_skus)

        eta = mu + a[:, None] + b[None, :] + (U @ V.T)
        eta = np.clip(eta, -12.0, 12.0)  # Numerical stability guard
        lam = np.exp(eta)

        # Weighted Poisson negative log-likelihood + scale-aware L2 regularization
        nll = np.sum(weights * (lam - Y * eta))
        reg = 0.5 * self.l2_reg * (np.sum(a ** 2) + np.sum(b ** 2)) + 0.5 * reg_uv * (
            np.sum(U ** 2) + np.sum(V ** 2)
        )
        loss = float(nll + reg)

        residual = weights * (lam - Y)
        grad_mu = np.array([np.sum(residual)], dtype=np.float64)
        grad_a = np.sum(residual, axis=1) + self.l2_reg * a
        grad_b = np.sum(residual, axis=0) + self.l2_reg * b
        grad_U = (residual @ V) + reg_uv * U
        grad_V = (residual.T @ U) + reg_uv * V

        grad = np.concatenate(
            [grad_mu, grad_a, grad_b, grad_U.ravel(), grad_V.ravel()]
        )
        return loss, grad

    def _huber_weights(self, Y: np.ndarray, lam: np.ndarray) -> np.ndarray:
        """
        Bounded-influence inverse-squared deviance weights so severe anomaly
        cells cannot pull the low-rank factors U, V toward themselves.
        """
        dev = compute_poisson_deviance_residual(Y, lam)
        abs_dev = np.abs(dev)
        return np.where(
            abs_dev > self.robust_clip,
            (self.robust_clip / np.maximum(abs_dev, 1e-6)) ** 2,
            1.0,
        )

    def fit(self, count_matrix: pd.DataFrame) -> "LowRankPoissonModel":
        """
        Fit the low-rank Poisson model on a Store x SKU nonnegative count matrix.
        """
        Y = count_matrix.to_numpy(dtype=np.float64)
        if np.any(Y < 0):
            raise ValueError("Count matrix must be nonnegative for Poisson modelling.")

        n_stores, n_skus = Y.shape
        self.store_ids_ = list(count_matrix.index.astype(str))
        self.product_ids_ = list(count_matrix.columns.astype(str))

        rng = np.random.default_rng(self.random_state)
        med_y = max(float(np.median(Y)), float(np.mean(Y)) * 0.25, 1e-2)
        reg_uv = max(self.l2_reg, self.l2_reg * max(1.0, med_y) * 2.5)

        # Robust initialization from row/column medians so localized spikes do not
        # inflate initial baseline estimates.
        mu0 = np.log(med_y)
        row_meds = np.maximum(np.median(Y, axis=1), 1e-2)
        col_meds = np.maximum(np.median(Y, axis=0), 1e-2)
        a0 = np.log(row_meds) - mu0
        b0 = np.log(col_meds) - mu0
        lam_init = np.exp(np.clip(mu0 + a0[:, None] + b0[None, :], -12.0, 12.0))
        weights0 = self._huber_weights(Y, lam_init)

        U0 = rng.normal(0.0, 0.05, size=(n_stores, self.rank))
        V0 = rng.normal(0.0, 0.05, size=(n_skus, self.rank))
        theta0 = np.concatenate([np.array([mu0]), a0, b0, U0.ravel(), V0.ravel()])

        # Stage 1: Initial Huber-weighted low-rank Poisson MLE
        res1 = minimize(
            self._objective_and_grad,
            theta0,
            args=(Y, weights0, reg_uv),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": self.max_iter},
        )

        # Stage 2: IRLS Huber-weighted refit using Stage 1 low-rank expected rates
        mu1, a1, b1, U1, V1 = self._unpack_params(res1.x, n_stores, n_skus)
        lam1 = np.exp(np.clip(mu1 + a1[:, None] + b1[None, :] + U1 @ V1.T, -12.0, 12.0))
        weights = self._huber_weights(Y, lam1)

        res2 = minimize(
            self._objective_and_grad,
            res1.x,
            args=(Y, weights, reg_uv),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": self.max_iter},
        )

        mu, a, b, U, V = self._unpack_params(res2.x, n_stores, n_skus)
        eta = np.clip(mu + a[:, None] + b[None, :] + U @ V.T, -12.0, 12.0)
        lam = np.exp(eta)

        # Enforce strictly positive rates
        assert np.all(lam > 0.0), "Predicted Poisson rates must be strictly positive."

        self.mu_ = mu
        self.store_effects_ = a
        self.sku_effects_ = b
        self.U_ = U
        self.V_ = V
        self.expected_matrix_ = pd.DataFrame(
            lam, index=self.store_ids_, columns=self.product_ids_
        )

        dev_final = compute_poisson_deviance_residual(Y, lam)
        self.fit_summary_ = LowRankPoissonFitSummary(
            n_stores=n_stores,
            n_skus=n_skus,
            rank=self.rank,
            l2_reg=self.l2_reg,
            converged=bool(res2.success),
            n_iter=int(res2.nit),
            mean_deviance=round(float(np.mean(dev_final ** 2)), 4),
            min_expected_rate=round(float(np.min(lam)), 4),
            max_expected_rate=round(float(np.max(lam)), 4),
        )
        return self

    def predict_expected_matrix(self) -> pd.DataFrame:
        """Return the fitted strictly positive Store x SKU expected count matrix."""
        if self.expected_matrix_ is None:
            raise RuntimeError("Model must be fitted before calling predict_expected_matrix().")
        return self.expected_matrix_.copy()

    def get_latent_factors(self) -> Dict[str, pd.DataFrame]:
        """Return interpretable store and SKU baseline effects and latent factors."""
        if self.store_effects_ is None or self.sku_effects_ is None:
            raise RuntimeError("Model must be fitted first.")
        store_df = pd.DataFrame(
            {
                "store_id": self.store_ids_,
                "store_log_effect": self.store_effects_,
                "store_rate_multiplier": np.exp(self.store_effects_),
            }
        )
        for k in range(self.rank):
            store_df[f"latent_u{k + 1}"] = self.U_[:, k]

        sku_df = pd.DataFrame(
            {
                "product_id": self.product_ids_,
                "sku_log_effect": self.sku_effects_,
                "sku_rate_multiplier": np.exp(self.sku_effects_),
            }
        )
        for k in range(self.rank):
            sku_df[f"latent_v{k + 1}"] = self.V_[:, k]

        return {"stores": store_df, "skus": sku_df}
