"""Tests for stock value forecasting models.

Covers:
- ARIMA
- Random Forest
- XGBoost
- Exponential Smoothing
"""
from __future__ import annotations

import numpy as np

from models.forecasting import compare_value_forecasts


def _synthetic_closes(n: int = 220) -> list[float]:
    """Generate smooth but noisy upward-trending close series."""
    rng = np.random.default_rng(42)
    base = 100.0
    values = []
    for t in range(n):
        seasonal = 2.0 * np.sin(t / 14.0)
        drift = 0.03 * t
        noise = rng.normal(0, 0.8)
        base = max(1.0, base + 0.2 + seasonal * 0.02 + noise * 0.1 + drift * 0.005)
        values.append(float(base))
    return values


def test_compare_value_forecasts_has_all_models():
    closes = _synthetic_closes(240)
    out = compare_value_forecasts(
        ticker="AAPL",
        closes=closes,
        effective_date="2026-06-30",
        alt_features={"text_sentiment_mean": 0.2, "product_discount_prevalence": 0.3},
        horizon_days=1,
        test_size=20,
    )

    model_names = {m.model_name for m in out.models}
    assert "ARIMA" in model_names
    assert "RandomForest" in model_names
    assert "XGBoost" in model_names
    assert "ExponentialSmoothing" in model_names


def test_value_forecasts_have_predictions_and_metrics():
    closes = _synthetic_closes(220)
    out = compare_value_forecasts(
        ticker="AAPL",
        closes=closes,
        effective_date="2026-06-30",
        alt_features={"text_sentiment_mean": 0.1},
    )

    for m in out.models:
        assert m.actual_last is not None
        assert m.baseline_pred is not None
        assert m.augmented_pred is None
        assert m.augmented_metrics.mae is None
        assert m.augmented_trajectory == []
        assert m.baseline_metrics.mae is not None
        assert m.baseline_metrics.rmse is not None


def test_insufficient_history_degrades_gracefully():
    closes = _synthetic_closes(25)
    out = compare_value_forecasts(
        ticker="AAPL",
        closes=closes,
        effective_date="2026-06-30",
    )
    assert len(out.models) == 1
    assert out.models[0].degraded is True
    assert out.models[0].reason == "insufficient_price_history"
