"""API layer — RESTful endpoints for the forecasting platform.

Exposes the same capabilities as the UI programmatically.
All endpoints return structured JSON with metadata.
"""
from __future__ import annotations

import uuid

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(
    title="Alternative Data Equity Forecasting API",
    version="2.0.0",
    description="Forecast equity returns using market + alternative data signals.",
)


class ForecastRequest(BaseModel):
    ticker: str


class ForecastResponse(BaseModel):
    ticker: str
    run_id: str
    effective_date: str
    baseline_direction: str
    baseline_probability_up: float
    augmented_direction: str | None = None
    augmented_probability_up: float | None = None
    prediction_delta: float | None = None
    source_coverage: float
    degraded_mode: bool
    degraded_reasons: list[str] = []


class CoverageResponse(BaseModel):
    ticker: str
    overall_coverage: float
    market_available: bool
    reddit_available: bool
    news_available: bool
    fundamentals_available: bool
    filings_available: bool
    vision_available: bool
    sources_active: int


class ValueForecastModelResponse(BaseModel):
    name: str
    baseline_pred: float | None = None
    augmented_pred: float | None = None
    actual_last: float | None = None
    delta_pred: float | None = None
    baseline_mae: float | None = None
    augmented_mae: float | None = None
    baseline_rmse: float | None = None
    augmented_rmse: float | None = None


class ValueForecastResponse(BaseModel):
    ticker: str
    effective_date: str
    horizon_days: int
    models: list[ValueForecastModelResponse]


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": "2.0.0"}


@app.get("/tickers")
def get_supported_tickers() -> dict:
    from pipelines.signals.resolver import supported_tickers
    return {"tickers": supported_tickers()}


@app.post("/forecast", response_model=ForecastResponse)
def run_forecast(request: ForecastRequest) -> ForecastResponse:
    """Run full forecast pipeline for a ticker."""
    from agents.tools.mcp_tools import (
        run_baseline_forecast,
        run_augmented_forecast,
        get_signal_coverage,
    )
    from pipelines.signals.resolver import resolve_ticker

    ticker = request.ticker.upper()
    resolved = resolve_ticker(ticker)
    if not resolved:
        raise HTTPException(status_code=404, detail=f"Ticker '{ticker}' not supported")

    run_id = str(uuid.uuid4())[:8]

    # Run baseline
    baseline = run_baseline_forecast(ticker)
    if not baseline["success"]:
        raise HTTPException(status_code=503, detail=f"Baseline forecast failed: {baseline.get('error')}")

    # Coverage check
    coverage = get_signal_coverage(ticker)

    # Run augmented if coverage sufficient
    augmented = None
    if any(coverage.get("source_details", {}).get(name, {}).get("available")
           for name in ("reddit", "news", "fundamentals", "filings")):
        augmented = run_augmented_forecast(ticker)
        if not augmented.get("success"):
            augmented = None

    delta = None
    if augmented:
        delta = round(augmented["probability_up"] - baseline["probability_up"], 4)

    return ForecastResponse(
        ticker=ticker,
        run_id=run_id,
        effective_date=baseline["effective_date"],
        baseline_direction=baseline["direction"],
        baseline_probability_up=baseline["probability_up"],
        augmented_direction=augmented["direction"] if augmented else None,
        augmented_probability_up=augmented["probability_up"] if augmented else None,
        prediction_delta=delta,
        source_coverage=coverage["overall_coverage"],
        degraded_mode=augmented is None,
        degraded_reasons=["historical_alternative_features_unavailable"] if augmented is None else [],
    )


@app.get("/coverage/{ticker}", response_model=CoverageResponse)
def get_coverage(ticker: str) -> CoverageResponse:
    """Get signal coverage report for a ticker."""
    from agents.tools.mcp_tools import get_signal_coverage

    coverage = get_signal_coverage(ticker.upper())
    details = coverage.get("source_details", {})

    return CoverageResponse(
        ticker=ticker.upper(),
        overall_coverage=coverage["overall_coverage"],
        market_available=details.get("market", {}).get("available", False),
        reddit_available=details.get("reddit", {}).get("available", False),
        news_available=details.get("news", {}).get("available", False),
        fundamentals_available=details.get("fundamentals", {}).get("available", False),
        filings_available=details.get("filings", {}).get("available", False),
        vision_available=details.get("vision", {}).get("available", False),
        sources_active=coverage["sources_available"],
    )


@app.get("/forecast/value/{ticker}", response_model=ValueForecastResponse)
def run_value_forecast(ticker: str, horizon_days: int = 1) -> ValueForecastResponse:
    """Run next-day/short-horizon stock value forecasting using multiple models.

    Models included:
    - ARIMA
    - Random Forest
    - XGBoost
    - Exponential Smoothing
    """
    from ingestion.market import fetch_market_data
    from agents.tools.mcp_tools import get_text_signals
    from models.forecasting import compare_value_forecasts

    ticker_up = ticker.upper()
    snapshots, ingestion = fetch_market_data(ticker_up)
    if not ingestion.success or len(snapshots) < 40:
        raise HTTPException(status_code=503, detail="insufficient_market_data_for_value_forecast")

    closes = [float(s.adj_close) for s in snapshots]
    effective_date = snapshots[-1].date

    # Use text signals as readily-available alt feature source for API run
    text_result = get_text_signals(ticker_up)
    alt_features = text_result.get("features", {}) if text_result.get("success") else {}

    comparison = compare_value_forecasts(
        ticker=ticker_up,
        closes=closes,
        effective_date=effective_date,
        alt_features=alt_features,
        horizon_days=horizon_days,
        test_size=20,
    )

    out_models: list[ValueForecastModelResponse] = []
    for m in comparison.models:
        out_models.append(
            ValueForecastModelResponse(
                name=m.model_name,
                baseline_pred=m.baseline_pred,
                augmented_pred=m.augmented_pred,
                actual_last=m.actual_last,
                delta_pred=m.delta_pred,
                baseline_mae=m.baseline_metrics.mae,
                augmented_mae=m.augmented_metrics.mae,
                baseline_rmse=m.baseline_metrics.rmse,
                augmented_rmse=m.augmented_metrics.rmse,
            )
        )

    return ValueForecastResponse(
        ticker=comparison.ticker,
        effective_date=comparison.effective_date,
        horizon_days=comparison.horizon_days,
        models=out_models,
    )
