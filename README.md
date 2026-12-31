# Alternative Data Equity Forecasting Platform

An equity research prototype with market-only forecasts and current observations from Reddit, Yahoo Finance news, Finviz, and SEC EDGAR. Two dated SEC experiments test whether filing metadata improves next-session direction or post-filing volatility forecasts. Neither found a stable incremental gain from the SEC fields tested. In the larger 24-company 8-K study, a market/event model did reduce volatility error by 22.5% against a simple persistence reference; adding SEC item codes did not help that model.

## What runs today

| Component | Current use | Historical model input? |
| --- | --- | --- |
| Adjusted daily prices (`yfinance`) | Next-session direction and seven-session price paths | Yes |
| Reddit posts | Recent mention and engagement summaries when API access is configured | No |
| Yahoo Finance news | Recent dated headline counts and keyword sentiment | No |
| Finviz | Current valuation and ownership snapshot | No |
| SEC EDGAR | Recent filing metadata in the app; dated submissions backfills in two experiments | Yes, in the separate SEC experiments |

The live direction model is logistic regression on lagged market returns. ARIMA, exponential smoothing, Random Forest, and XGBoost produce market-only adjusted-close paths. Their holdout errors use different prediction protocols, so the app does not rank them by those numbers. Current alternative-source snapshots are descriptive evidence; none is copied into a historical training row or used in the live forecast. Source availability is not predictive confidence.

## Quick start

From the repository root in PowerShell, using Python 3.10+ and `uv`:

```powershell
uv venv .venv
. .\.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit. The **View** control offers **Live ticker** and **Historical study**. In Live ticker, select a symbol and click **Run research**; the first run can take about a minute while the value models fit. The chart shows observed adjusted closes first; dashed model paths start at the last observed close and extend over the next seven NYSE sessions. The source cards report observations, missing fields, observation times, and cache age. A source that cannot be reached stays unavailable.

Select **Historical study** to see the recorded 24-company, 550-event 8-K experiment without fetching live data. It shows the three holdout MAEs and the paired SEC item-code finding, with a short pointer to the earlier five-ticker direction pilot. The pooled result does not depend on the ticker selected in Live ticker; its compact recorded values live in [`docs/event_volatility_results.json`](docs/event_volatility_results.json).

For a short walkthrough:

1. Show the last observed session and where the shaded projection region begins.
2. Read the next-session direction estimate as **uncalibrated**, then inspect the price paths and the holdout caveat.
3. Check the four source cards. Point out that their coverage and freshness describe data access, not model quality.
4. Select **Historical study** to discuss the 8-K event study, then use [the study report](docs/event_volatility_experiment.md) for its protocol and limits. The earlier [direction pilot](docs/historical_experiment.md) is documented separately.

Reddit requires `REDDIT_CLIENT_ID`, `REDDIT_CLIENT_SECRET`, and a descriptive `REDDIT_USER_AGENT`. EDGAR requests require `SEC_USER_AGENT` containing a real contact identity. Set these in your local shell; do not commit credentials or contact details. News and Finviz can still be unavailable because of source access or response changes. The app can display the market-only result when an alternative source is missing.

## API

In a second terminal, activate the same virtual environment and run `uvicorn api.main:app --reload`. The main endpoints are `GET /health`, `GET /tickers`, `POST /forecast`, `GET /coverage/{ticker}`, and `GET /forecast/value/{ticker}?horizon_days=7`.

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/forecast `
  -ContentType application/json -Body '{"ticker":"AAPL"}'
```

Example response shape, using illustrative fixture values rather than a live prediction:

```json
{
  "ticker": "AAPL",
  "run_id": "4a9b2c1d",
  "effective_date": "2026-06-30",
  "baseline_direction": "up",
  "baseline_probability_up": 0.53,
  "augmented_direction": null,
  "augmented_probability_up": null,
  "prediction_delta": null,
  "source_coverage": 0.4,
  "degraded_mode": false,
  "degraded_reasons": []
}
```

`baseline_probability_up` is an uncalibrated model output. `source_coverage` is the fraction of five sources with observations, including market data. Null augmented fields mean no live augmented model was deployed. A successful market-only response is not a degraded run.

## Historical SEC direction pilot

Run the dated panel and paired backtest after setting `SEC_USER_AGENT` in the current shell:

```powershell
$env:SEC_USER_AGENT = "Your Name your@email.com"
python -m pipelines.phase2 --start 2021-12-21 --end 2026-12-22
```

The command backfills historical prices and SEC submission metadata on demand. It writes `data/phase2/panel.csv` and `data/phase2/report.json`; `data/` is Git-ignored. No multi-day polling is needed. The predeclared AAPL, MSFT, AMZN, TSLA, and LOGI pilot yielded 6,275 paired ticker-session rows and 321 filing-event sessions in the 2026-12-22 run. Across three expanding-window tests, market-plus-SEC logistic AUC differences were -0.0002, +0.0103, and +0.0060; Brier differences were +0.0005, -0.0002, and +0.0002 (lower is better). This is mixed evidence, with no consistent predictive improvement. See [the protocol, full results, and limits](docs/historical_experiment.md) before interpreting the numbers.

The target is next-session adjusted-close direction at a 5 p.m. New York cutoff. Filing metadata becomes eligible only after a complete NYSE session following its filing and acceptance dates. Reddit, recent news, and Finviz remain outside this historical panel because the current adapters do not provide defensible dated archives for them.

## Historical 8-K event-volatility study

A separate, fixed 24-company experiment asks whether SEC 8-K item codes improve a forecast of five-session realized volatility **after a filing event**, beyond market and event context. The 2025–2026 holdout contained 550 events. A market/event ridge model reduced MAE by 22.5% versus a simple trailing-volatility reference, but adding the SEC item codes made MAE 0.7% worse than the matched market/event model. The paired interval for the SEC difference crossed zero. The **Historical study** app view displays this recorded comparison; [the study report](docs/event_volatility_experiment.md) gives the protocol, coverage audit, diagnostics, and limits. The live ticker forecasts remain market-only.

To reproduce the study in the activated environment, use a descriptive SEC contact identity:

```powershell
$env:SEC_USER_AGENT = "Your Name your@email.com"
python -m pipelines.phase4
```

The command writes the full audit, event panel, and held-out predictions under ignored `data/phase4/`. It downloads historical records on demand; it does not wait for new observations to accumulate. The app reads the **recorded** result extract in `docs/event_volatility_results.json`, so rerunning the command does not silently change the published UI. A later run can differ if upstream SEC records or adjusted prices change; record it as a revision before changing the published extract.

## Repository map

```text
app.py / api/main.py     Live research UI and HTTP endpoints
ingestion/              Market and alternative-source adapters
features/               Source summaries with support and missingness metadata
models/                 Direction and value-model prototypes; paired backtest
pipelines/              Live snapshot and dated SEC panel workflows
services/go-scraper/    Optional concurrent HTTP batch fetcher
tests/                  Offline Python and local-server Go checks
```

The Go fetcher handles generic concurrent HTTP requests with pacing and retries. It is optional; the live app uses Python source adapters. From `services/go-scraper`, run `go test ./...` and `go build -o go-scraper.exe ./cmd`. The executable is ignored by Git.

Run the Python checks with `python -m pytest tests -q`. For data fields and failure handling, see [data contracts](docs/data_contracts.md) and [failure modes](docs/failure_modes.md).

## Limits

This is a research prototype, not a trading system. Yahoo prices are an unofficial research feed and adjusted history can be revised. SEC submissions metadata is not filing prose; the app does not claim filing-text sentiment. The live SEC adapter counts 10-K, 10-Q, and 8-K, so it does not cover the 20-F/6-K reporting pattern of foreign issuers such as SONY. The five-ticker pilot is small, selected from currently supported firms, and has survivorship and sector concentration limits. It does not establish calibrated probabilities, portfolio returns, or value from every alternative source.
