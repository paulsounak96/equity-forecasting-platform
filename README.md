# Alternative Data Equity Forecasting Platform

Research prototype for comparing market-only equity forecasts with signals from Reddit, Yahoo Finance news, Finviz, and SEC EDGAR. The repository contains ingestion adapters, feature builders, direction and value model prototypes, a FastAPI service, a Streamlit UI, and an optional concurrent Go HTTP fetcher.

## Current behavior

- Market prices come from `yfinance`. The market-only direction endpoint trains a logistic model on lagged returns and predicts the next unobserved return.
- Reddit requires `REDDIT_CLIENT_ID` and `REDDIT_CLIENT_SECRET`. News uses `yfinance`; Finviz uses `finvizfinance`; SEC submissions use the public EDGAR JSON API. Unavailable sources return empty results. Source coverage is reported separately from predictive value.
- The API's direction forecast is **baseline only** until a dated historical alternative-data panel is available. A current alternative-data snapshot cannot be used to backtest an augmented model.
- ARIMA, exponential smoothing, Random Forest, and XGBoost value models have chronological holdout metrics and forward trajectories. The value API currently uses market history only. Alternative-data lift is not established by those metrics.
- SEC ingestion retrieves filing metadata, not filing body text. Features include form counts and filing recency; a title-based sentiment value is also available but should not be treated as risk-factor or MD&A analysis.
- Vision and legacy product-signal modules are experimental and are not evidence of a live alternative-data forecast.

## Run

Use Python 3.10+ and create a virtual environment with `uv venv .venv`. Activate it, then run `uv pip install -r requirements.txt`. Start the UI with `streamlit run app.py` or the API with `uvicorn api.main:app --reload`. Run tests with `python -m pytest tests -q`. Go is optional; build the fetcher from `services/go-scraper` with `go build -o go-scraper.exe ./cmd`.

API endpoints: `GET /health`, `GET /tickers`, `POST /forecast`, `GET /coverage/{ticker}`, and `GET /forecast/value/{ticker}?horizon_days=7`.

Set `REDDIT_CLIENT_ID`, `REDDIT_CLIENT_SECRET`, and a descriptive `REDDIT_USER_AGENT` to fetch Reddit posts. Set `SEC_USER_AGENT` to an identity with a real contact email for EDGAR requests. Network access is needed for live ingestion. Cache files are written under `data/raw` and ignored by Git.

## Research gap

The main next step is to persist timestamped raw observations and build a ticker-by-trading-day feature panel with an explicit information cutoff. Then evaluate identical expanding-window splits for market-only and augmented models, fit preprocessing within each training fold, and report paired out-of-sample lift with coverage and missingness. Historical Finviz snapshots and SEC filing text need separate collection before those features can be evaluated point in time. The current implementation should be treated as a prototype, not as a validated trading signal.
