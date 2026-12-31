"""Tests for the API layer."""
from __future__ import annotations

from datetime import date, timedelta
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from api.main import app


@pytest.fixture
def client():
    return TestClient(app)


class TestHealthEndpoint:
    def test_health(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"
        assert resp.json()["version"] == "2.0.0"


class TestTickersEndpoint:
    def test_returns_tickers(self, client):
        resp = client.get("/tickers")
        assert resp.status_code == 200
        assert "tickers" in resp.json()
        assert isinstance(resp.json()["tickers"], list)
        assert len(resp.json()["tickers"]) > 0


class TestCoverageEndpoint:
    def test_coverage_keeps_its_shape_when_resolution_fails(self, client):
        with patch("pipelines.signals.resolver.resolve_ticker", side_effect=RuntimeError("lookup failed")):
            resp = client.get("/coverage/AAPL")
        assert resp.status_code == 200
        data = resp.json()
        assert data["sources_active"] == 0
        assert not data["market_available"]

    def test_coverage_supported_ticker(self, client):
        coverage = {"overall_coverage": 0.4, "sources_available": 2,
                    "source_details": {"market": {"available": True}, "news": {"available": True}}}
        with patch("pipelines.signals.live.get_signal_coverage", return_value=coverage):
            resp = client.get("/coverage/AAPL")
        assert resp.status_code == 200
        data = resp.json()
        assert data["ticker"] == "AAPL"
        assert "overall_coverage" in data
        assert data["market_available"] is True

    def test_coverage_unsupported_ticker(self, client):
        coverage = {"overall_coverage": 0.0, "sources_available": 0, "source_details": {}}
        with patch("pipelines.signals.live.get_signal_coverage", return_value=coverage):
            resp = client.get("/coverage/ZZZZ")
        assert resp.status_code == 200
        data = resp.json()
        assert data["overall_coverage"] == 0.0


class TestDirectionForecastEndpoint:
    def test_baseline_only_when_historical_alt_features_missing(self, client):
        baseline = {
            "success": True, "direction": "up", "probability_up": 0.53,
            "effective_date": "2026-06-30",
        }
        coverage = {
            "overall_coverage": 0.5,
            "source_details": {"news": {"available": True}},
        }
        with patch("pipelines.signals.live.run_baseline_forecast", return_value=baseline), \
             patch("pipelines.signals.live.get_signal_coverage", return_value=coverage):
            resp = client.post("/forecast", json={"ticker": "AAPL"})

        assert resp.status_code == 200
        data = resp.json()
        assert data["effective_date"] == "2026-06-30"
        assert data["source_coverage"] == 0.5
        assert data["augmented_probability_up"] is None
        assert data["degraded_mode"] is False
        assert data["degraded_reasons"] == []


class TestValueForecastEndpoint:
    def test_value_forecast_supported_ticker(self, client):
        from ingestion.market import IngestionResult, MarketSnapshot
        from models.forecasting.train_forecast import ForecastComparison, ModelForecastOutput, ForecastMetrics

        snapshots = [MarketSnapshot("AAPL", (date(2026, 1, 1) + timedelta(days=day)).isoformat(),
                                    100, 101, 99, 100, 100, 1000) for day in range(40)]
        ingestion = IngestionResult("test", "AAPL", 40, 0, None, None, 0)
        output = ModelForecastOutput("ARIMA", baseline_pred=101.0,
                                     baseline_metrics=ForecastMetrics(mae=1.0, rmse=1.2))
        comparison = ForecastComparison("AAPL", 1, "2026-02-09", [output])
        with patch("ingestion.market.fetch_market_data", return_value=(snapshots, ingestion)), \
             patch("models.forecasting.compare_value_forecasts", return_value=comparison):
            resp = client.get("/forecast/value/AAPL")
        assert resp.status_code == 200
        data = resp.json()
        assert data["ticker"] == "AAPL"
        assert "models" in data
        assert isinstance(data["models"], list)
        assert len(data["models"]) == 1
        assert data["models"][0]["name"] == "ARIMA"
        assert data["models"][0]["baseline_pred"] == 101.0
        assert data["models"][0]["augmented_pred"] is None
        assert data["models"][0]["augmented_mae"] is None

    def test_value_forecast_bad_ticker(self, client):
        resp = client.get("/forecast/value/ZZZZZZ")
        assert resp.status_code == 404

    @pytest.mark.parametrize("horizon", [0, -1, 31])
    def test_value_forecast_rejects_invalid_horizon(self, client, horizon):
        resp = client.get(f"/forecast/value/AAPL?horizon_days={horizon}")
        assert resp.status_code == 422
