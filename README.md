# Alternative Data Equity Forecasting Platform

Research prototype that places market-only equity forecasts beside current signals from Reddit, Yahoo Finance news, Finviz, and SEC EDGAR. The repository contains ingestion adapters, feature builders, direction and value model prototypes, a FastAPI service, a Streamlit UI, and an optional concurrent Go HTTP fetcher.

## Current behavior

- Market prices come from `yfinance`. Daily bars stop at the last session complete by 5 p.m. New York time. The market-only direction endpoint trains a logistic model on lagged returns and predicts the next unobserved return.
- Reddit requires `REDDIT_CLIENT_ID` and `REDDIT_CLIENT_SECRET`. News uses `yfinance`; Finviz uses `finvizfinance`; SEC submissions use the public EDGAR JSON API. Unavailable sources return empty results. Source coverage is reported separately from predictive value.
- The live API's direction forecast is **market only**. A separate historical experiment compares market and market-plus-SEC direction models on dated rows; current Reddit, news, and Finviz snapshots never enter that backtest.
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

Select AAPL and click **Run research**. The first chart shows recent observed adjusted closes, then appends available seven-session model paths on future NYSE trading dates. The vertical marker is the last observed close, and the shaded region contains projections. Read the market-only next-session direction, then inspect each source card. The source count reports availability, not forecast confidence. Missing credentials or denied source access leave that card unavailable. The first run can take a minute while value models fit; subsequent runs use a 15-minute UI cache.

For a short walkthrough: show where the observed series ends and model projections begin, inspect the direction estimate and holdout caveat, then open the alternative-source cards and point out observation time, cache age, and missing fields. The historical SEC metadata pilot is a separate pooled experiment, described below; its result is not a ticker-specific forecast diagnostic. `GET /forecast/value/AAPL?horizon_days=7` exposes the same market-only value model family with `null` augmented fields.

Start the API with `uvicorn api.main:app --reload` or run the Python checks with `python -m pytest tests -q`. Go is optional; from `services/go-scraper`, run `go test ./...` and `go build -o go-scraper.exe ./cmd`. The executable is Git-ignored. The Go binary is a generic concurrent HTTP fetcher. Its request pacing and retries are covered by local HTTP tests; source-specific authentication remains in the Python adapters.

API endpoints: `GET /health`, `GET /tickers`, `POST /forecast`, `GET /coverage/{ticker}`, and `GET /forecast/value/{ticker}?horizon_days=7`.

Set `REDDIT_CLIENT_ID`, `REDDIT_CLIENT_SECRET`, and a descriptive `REDDIT_USER_AGENT` to fetch Reddit posts. Set `SEC_USER_AGENT` to an identity with a real contact email for EDGAR requests. Network access is needed for live ingestion. Cache files are written under `data/raw` and ignored by Git.

`uv pip install -e . --no-deps` also works after installing the requirements if you want an editable package. Historical prices are fetched on demand; unverified files from the retired price pipeline are not used as research inputs.

## Historical experiment

The Phase 2 command backfills five years of daily prices and SEC submission metadata for the predeclared AAPL, MSFT, AMZN, TSLA, and LOGI pilot. It builds a dated ticker-session panel, audits source coverage, and runs paired expanding-window market-only and market-plus-SEC direction tests only when the coverage gate passes. It takes minutes, not days of polling. See [the protocol and measured pilot results](docs/historical_experiment.md).

Set `SEC_USER_AGENT` to a descriptive identity with a real contact email, then run:

```powershell
. .\.venv\Scripts\Activate.ps1
$env:SEC_USER_AGENT = "Your Name your@email.com"
python -m pipelines.phase2 --start 2021-12-21 --end 2026-12-22
```

The command writes `data/phase2/report.json` and, if the gate passes, `data/phase2/panel.csv`. Raw source caches and outputs are Git-ignored. Live Reddit, news, and Finviz observations remain descriptive. The pilot does not establish a stable predictive improvement or a trading signal.
