# Alternative Data Equity Forecasting Platform

Research prototype that places market-only equity forecasts beside current signals from Reddit, Yahoo Finance news, Finviz, and SEC EDGAR. The repository contains ingestion adapters, feature builders, direction and value model prototypes, a FastAPI service, a Streamlit UI, and an optional concurrent Go HTTP fetcher.

## Current behavior

- Market prices come from `yfinance`. Daily bars stop at the last session complete by 5 p.m. New York time. The market-only direction endpoint trains a logistic model on lagged returns and predicts the next unobserved return.
- Reddit requires `REDDIT_CLIENT_ID` and `REDDIT_CLIENT_SECRET`. News uses `yfinance`; Finviz uses `finvizfinance`; SEC submissions use the public EDGAR JSON API. Unavailable sources return empty results. Source coverage is reported separately from predictive value.
- The API's direction forecast is **baseline only** until a dated historical alternative-data panel is available. A current alternative-data snapshot cannot be used to backtest an augmented model.
- ARIMA, exponential smoothing, Random Forest, and XGBoost value models have chronological holdout diagnostics and forward trajectories from market history only. The API returns `null` for augmented value fields. The holdout errors use different prediction protocols and should not be used to rank models.
- SEC ingestion retrieves filing metadata, not filing body text. Features include form counts and filing recency; filing sentiment is missing until actual filing text is available.
- The Streamlit app has one entry point, `app.py` at the repository root. It shows market-only forecasts and four recent alternative-source cards with counts, observation times, cache age, and missing states. The old `ui/` directory and Finviz chart path were removed.

## Run

Use Python 3.10+ and `uv`:

```powershell
uv venv .venv
. .\.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
streamlit run app.py
```

Select AAPL and click **Run research**. Read the market-only next-session direction and seven-session value paths, then inspect each source card. The source count reports availability, not forecast confidence. Missing credentials or denied source access leave that card unavailable. The first run can take a minute while value models fit; subsequent runs use a 15-minute UI cache.

For a short walkthrough: show the latest market session and direction estimate, inspect the available value paths while reading the holdout caveat, then open the alternative-source cards and point out observation time, cache age, and any missing fields. The blue notice explains why no augmented prediction is displayed. `GET /forecast/value/AAPL?horizon_days=7` exposes the same market-only value model family with `null` augmented fields.

Start the API with `uvicorn api.main:app --reload` or run the Python checks with `python -m pytest tests -q`. Go is optional; from `services/go-scraper`, run `go test ./...` and `go build -o go-scraper.exe ./cmd`. The executable is Git-ignored. The Go binary is a generic concurrent HTTP fetcher. Its request pacing and retries are covered by local HTTP tests; source-specific authentication remains in the Python adapters.

API endpoints: `GET /health`, `GET /tickers`, `POST /forecast`, `GET /coverage/{ticker}`, and `GET /forecast/value/{ticker}?horizon_days=7`.

Set `REDDIT_CLIENT_ID`, `REDDIT_CLIENT_SECRET`, and a descriptive `REDDIT_USER_AGENT` to fetch Reddit posts. Set `SEC_USER_AGENT` to an identity with a real contact email for EDGAR requests. Network access is needed for live ingestion. Cache files are written under `data/raw` and ignored by Git.

`uv pip install -e . --no-deps` also works after installing the requirements if you want an editable package. Historical prices are fetched on demand; unverified files from the retired price pipeline are not used as research inputs.

## Research gap

The next experiment can start from historical daily prices and SEC filing metadata available on demand. It does not require waiting for daily snapshots to accumulate. Build a ticker-by-trading-session panel with a fixed information cutoff and conservative filing availability rule, then evaluate identical expanding-window splits for market-only and filing-augmented models. Fit preprocessing within each training fold, and report paired out-of-sample results with coverage and missingness. Current Reddit, news, and Finviz snapshots remain descriptive until a permitted dated archive is available. This is a research prototype, not a validated trading signal.
