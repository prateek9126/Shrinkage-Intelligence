"""
Unit tests for Phase 3: Low-Rank Poisson Matrix Model and Anomaly Detection.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.anomaly_detection import PoissonAnomalyDetector, classify_severity
from src.poisson_model import LowRankPoissonModel, compute_poisson_deviance_residual


def test_poisson_model_nonnegative_rates_and_spike_detection():
    rng = np.random.default_rng(7)
    n_stores, n_skus = 8, 25

    # True low-rank Poisson baseline
    u = rng.normal(0.0, 0.25, size=(n_stores, 2))
    v = rng.normal(0.0, 0.25, size=(n_skus, 2))
    rates = np.exp(1.8 + u @ v.T)
    Y = rng.poisson(rates).astype(float)

    # Inject a strong localized anomaly at cell (2, 10)
    Y[2, 10] += 45.0

    count_df = pd.DataFrame(
        Y,
        index=[f"STR-{i+1:03d}" for i in range(n_stores)],
        columns=[f"SKU-{j+1:03d}" for j in range(n_skus)],
    )

    model = LowRankPoissonModel(rank=2, l2_reg=0.05, random_state=7).fit(count_df)
    expected_df = model.predict_expected_matrix()

    assert expected_df.shape == (n_stores, n_skus)
    assert np.all(expected_df.to_numpy() > 0.0)

    dev = compute_poisson_deviance_residual(Y, expected_df.to_numpy())
    # Injected anomaly cell should produce the largest positive deviance residual
    max_pos = np.unravel_index(np.argmax(dev), dev.shape)
    assert max_pos == (2, 10)
    assert dev[2, 10] > 4.0


def test_configurable_severity_thresholds():
    custom = {"low": 1.5, "medium": 2.0, "high": 3.0, "critical": 4.0}
    scores = np.array([0.5, 1.7, 2.5, 3.5, 4.5])
    labels = classify_severity(scores, thresholds=custom)
    assert list(labels) == ["Normal", "Low Risk", "Medium Risk", "High Risk", "Critical Risk"]
