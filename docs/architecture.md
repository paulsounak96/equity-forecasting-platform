# Architecture

The app and historical experiments share source adapters, but they answer different questions.

```text
app.py ──> pipelines/research_snapshot.py ──> market-only direction/value models
                                      └─────> current Reddit, news, Finviz, SEC summaries

api/main.py ──> live source coverage and market-only forecast endpoints

pipelines/phase2.py ──> historical prices + SEC submissions
                    └─> dated NYSE panel ──> paired out-of-sample backtest
```

`ingestion/` owns network calls and caches. `features/` computes source summaries with support counts and missingness. `models/forecasting/` contains the four market-only value prototypes. `pipelines/signals/live.py` serves the API's source coverage and direction estimate. The Go service in `services/go-scraper/` is a separate, optional generic HTTP fetcher. The app does not use it for source-specific authentication or parsing.

The live UI and API do not deploy an augmented forecast. Current Reddit, Yahoo news, and Finviz records have no matching historical training panel in this repository. The dated SEC workflow uses `ingestion/filings/history.py` for submissions, `pipelines/historical_panel.py` for NYSE alignment, and `models/evaluation/paired_backtest.py` for matched market-only and market-plus-SEC comparisons. `models/augmented/` and `models/evaluation/benchmark.py` are older matrix-level prototypes; their output is not the measured SEC pilot result.

EDGAR supplies filing form, dates, acceptance time where available, and URLs. The project does not fetch filing body text. Form counts and recency are available; filing prose sentiment is missing.

The later 8-K volatility study follows a separate path: `pipelines/phase4.py` backfills the fixed cohort, `pipelines/event_volatility.py` builds event rows, and `models/evaluation/event_volatility.py` runs the paired validation and holdout test. It tests future five-session movement magnitude, not next-session direction. Streamlit's **Historical study** view reads a compact [recorded result](event_volatility_results.json); it does not recompute the study or deploy a new live forecast. The [full study writeup](event_volatility_experiment.md) gives its protocol and limits.
