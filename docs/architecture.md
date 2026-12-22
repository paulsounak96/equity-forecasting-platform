# Architecture

`app.py` is the Streamlit entry point. `api/main.py` exposes market direction, coverage, and value forecast endpoints. `ingestion/` contains source adapters. `features/` computes market, text, social, and fundamental summaries with support counts and missingness. `agents/tools/mcp_tools.py` links the API to the adapters and direction model. `models/forecasting/` contains the four value model prototypes. `services/go-scraper/` is an optional concurrent HTTP fetcher; Python handles source-specific parsing.

`python -m pipelines.phase2` runs a separate dated experiment. `ingestion/filings/history.py` collects SEC submissions and older sidecars, `pipelines/historical_panel.py` aligns filings and market bars to NYSE sessions, and `models/evaluation/paired_backtest.py` compares market-only and market-plus-SEC models. It does not feed live alternative-source snapshots into historical rows.

The market-only direction endpoint uses lagged market returns. It does not currently train an augmented live model. Alternative source observations are fetched for the current run, not stored as a dated historical training panel. The value models use only market history until such a panel exists. The model comparison code under `models/augmented/` and `models/evaluation/` is a prototype and should not be interpreted as measured alternative-data lift.

EDGAR returns filing form, date, and URL metadata. Text features currently include form counts and filing recency; filing body text is not collected. The retired product-scraping, vision, and chat modules were removed because they were unrelated to the current equity workflow.
