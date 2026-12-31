"""Tests for stock value forecasting models.

Covers:
- ARIMA
- Random Forest
- XGBoost
- Exponential Smoothing
"""
from __future__ import annotations

import numpy as np
import pytest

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
        alt_features={"text_sentiment_mean": 0.2},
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

    assert any(not model.degraded for model in out.models)
    for m in out.models:
        assert m.actual_last is not None
        assert m.augmented_pred is None
        assert m.augmented_metrics.mae is None
        assert m.augmented_trajectory == []
        if m.degraded:
            assert m.reason
            assert m.baseline_pred is None
        else:
            assert m.baseline_pred is not None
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


def test_model_fit_failure_is_reported_instead_of_renamed_fallback(monkeypatch):
    from models.forecasting import train_forecast

    def fail(*args, **kwargs):
        raise RuntimeError("fixture_fit_failure")

    monkeypatch.setattr(train_forecast, "_forecast_xgboost", fail)
    out = compare_value_forecasts("AAPL", _synthetic_closes(100), "2026-06-30")
    xgboost = next(model for model in out.models if model.model_name == "XGBoost")
    assert xgboost.degraded
    assert xgboost.reason == "holdout_failed:RuntimeError"
    assert xgboost.baseline_pred is None
    assert xgboost.baseline_trajectory == []


def test_arima_unconverged_fit_is_rejected(monkeypatch):
    from models.forecasting.train_forecast import _forecast_arima
    from statsmodels.tsa.arima import model as arima_model

    class UnconvergedFit:
        mle_retvals = {"converged": False}

        def forecast(self, steps):
            return np.full(steps, 100.0)

    class MockARIMA:
        def __init__(self, *args, **kwargs):
            pass

        def fit(self):
            return UnconvergedFit()

    monkeypatch.setattr(arima_model, "ARIMA", MockARIMA)
    with pytest.raises(ValueError, match="arima_not_converged"):
        _forecast_arima(np.full(30, 100.0), 1)


@pytest.mark.parametrize("bad_closes", [[100, 0] * 30, [100, float("nan")] * 30])
def test_bad_prices_are_rejected(bad_closes):
    with pytest.raises(ValueError, match="finite positive"):
        compare_value_forecasts("AAPL", bad_closes, "2026-06-30")
