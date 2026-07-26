"""Tests for the API layer."""
from __future__ import annotations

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
    def test_coverage_supported_ticker(self, client):
        resp = client.get("/coverage/AAPL")
        assert resp.status_code == 200
        data = resp.json()
        assert data["ticker"] == "AAPL"
        assert "overall_coverage" in data
        assert data["market_available"] is True

    def test_coverage_unsupported_ticker(self, client):
        resp = client.get("/coverage/ZZZZ")
        assert resp.status_code == 200
        data = resp.json()
        assert data["overall_coverage"] == 0.0


class TestValueForecastEndpoint:
    def test_value_forecast_supported_ticker(self, client):
        resp = client.get("/forecast/value/AAPL")
        assert resp.status_code == 200
        data = resp.json()
        assert data["ticker"] == "AAPL"
        assert "models" in data
        assert isinstance(data["models"], list)
        assert len(data["models"]) >= 1

        # If not degraded, these model names should appear
        names = {m.get("name") for m in data["models"]}
        if "all" not in names:
            assert "ARIMA" in names
            assert "RandomForest" in names
            assert "XGBoost" in names
            assert "ExponentialSmoothing" in names

    def test_value_forecast_bad_ticker(self, client):
        # May return 503 if market data cannot be fetched for invalid ticker
        resp = client.get("/forecast/value/ZZZZZZ")
        assert resp.status_code in (200, 503)
