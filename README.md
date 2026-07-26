# Alternative Data to Equity Forecasting Platform

**Senior Data Engineer / Applied Scientist Portfolio Project**

An end-to-end alternative-data-driven equity forecasting platform that ingests heterogeneous signals from four public sources, transforms them into coverage-aware features, and evaluates their incremental predictive value over market-only baselines.

The central question: **Given noisy, partially missing alternative data, when does it actually help forecasting, and how do we explain that honestly?**

---

## System Overview

The user provides a stock ticker. The system returns:
- A baseline (market-only) forecast
- An alternative-data-augmented forecast (when coverage allows)
- 7-day price trajectories from 4 model families
- Uncertainty, coverage, and confidence indicators
- An explanation of why the prediction shifted (or didn't)
- A chat interface for exploring results

**Supported tickers:** AAPL, LOGI, SONY, MSFT, GOOGL, AMZN, TSLA, NVDA, META

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│  app.py (Streamlit UI) ← entry point                                │
├─────────────────────────────────────────────────────────────────────┤
│  INGESTION LAYER (ingestion/)                                       │
│  ┌──────────┐ ┌──────────┐ ┌──────────────┐ ┌───────────┐         │
│  │  Market   │ │  Reddit  │ │ Yahoo News   │ │  Finviz   │         │
│  │ (yfinance)│ │  (PRAW)  │ │ (.news API)  │ │(finviz lib)│         │
│  └──────────┘ └──────────┘ └──────────────┘ └───────────┘         │
│  ┌──────────┐ ┌──────────────────────────────────────────┐         │
│  │SEC EDGAR │ │  Go Fetcher (optional, concurrent I/O)    │         │
│  │(JSON API)│ │  services/go-scraper (goroutines + rate   │         │
│  └──────────┘ │  limiting + exponential backoff)          │         │
│               └──────────────────────────────────────────┘         │
├─────────────────────────────────────────────────────────────────────┤
│  FEATURE ENGINEERING (features/)                                    │
│  market | text | social | fundamental | vision | aggregation        │
├─────────────────────────────────────────────────────────────────────┤
│  MODELS (models/)                                                   │
│  Direction: Logistic, DecisionTree, HistoricalMean                  │
│  Value:     ARIMA, ExpSmoothing, RandomForest, XGBoost (7-day)      │
│  Evaluation: Rolling time-split benchmarks                          │
│  Explainability: Feature attribution + delta interpretation         │
├─────────────────────────────────────────────────────────────────────┤
│  AGENT LAYER (agents/)                                              │
│  Keyword agent (built-in) + LLM agent (GPT-4o-mini, optional)      │
│  MCP tool interface for structured queries                          │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Data Sources

| Source | Library | What's collected | Signal type |
|--------|---------|-----------------|-------------|
| **Market** | `yfinance` | OHLCV price history, index benchmarks | Lagged returns, volatility, volume z-scores |
| **Reddit** | `praw` (optional) or JSON API | Posts from r/stocks, r/wallstreetbets, r/investing, r/options | Sentiment, mention velocity, engagement volume |
| **Yahoo News** | `yfinance .news` | Headlines, publishers, timestamps | Headline sentiment, publication frequency |
| **Finviz** | `finvizfinance` or HTTP | P/E, EPS, analyst targets, short float, insider ownership, chart images | Valuation ratios, analyst consensus, visual patterns |
| **SEC EDGAR** | JSON API (`sec.gov`) | 10-K, 10-Q, 8-K filings — risk factors, MD&A | Risk language delta, filing sentiment |

All sources are accessed via official APIs or unprotected public endpoints. No CAPTCHA risk.

---

## Models

### Direction Classification (next-day return up/down)
- **Baseline:** Logistic regression, decision tree, historical mean — market features only
- **Augmented:** Same architectures + alternative data features (text sentiment, social volume, fundamentals)

### Value Forecasting (7-day price trajectory)
- **ARIMA** — autoregressive integrated moving average
- **Exponential Smoothing** — trend + seasonality decomposition
- **Random Forest** — ensemble of decision trees with lagged features
- **XGBoost** — gradient-boosted trees with lagged + alternative features

All models trained on rolling time splits. No random shuffles. Augmented models never hide baseline performance.

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the UI

```bash
streamlit run app.py
```

### 3. (Optional) Enable LLM chat

```bash
pip install openai
```
Then enter your OpenAI API key in the sidebar.

### 4. (Optional) Enable Go concurrent fetching

Install Go from https://go.dev/dl/, then the app auto-compiles the binary on first use.
Or compile manually:

```bash
cd services/go-scraper
go build -o go-scraper.exe ./cmd
```

### 5. Run the FastAPI (programmatic access)

```bash
uvicorn api.main:app --reload
```

Endpoints:
- `GET /health` — service health
- `GET /tickers` — supported tickers
- `POST /forecast` — full pipeline for a ticker
- `GET /coverage?ticker=AAPL` — signal coverage

### 6. Run tests

```bash
pytest tests/ --tb=short -q
```

---

## Repository Structure

```
app.py                     # Streamlit UI (main entry point)
pyproject.toml             # Project metadata + pytest config
go.work                   # Go workspace (points to go-scraper)
requirements.txt           # Pinned Python dependencies

ingestion/
├── market/               # yfinance OHLCV + index benchmarks
├── reddit/               # PRAW or public JSON API
├── news/                 # yfinance .news headlines
├── fundamentals/         # Finviz fundamentals + chart images
├── filings/              # SEC EDGAR JSON API
├── vision/               # Finviz chart image fetching
└── go_fetcher.py         # Python wrapper for Go concurrent binary

features/
├── market_features.py    # Lagged returns, volatility, relative strength
├── text_features.py      # Sentiment from Reddit + News + SEC
├── social_features.py    # Post volume, upvote ratios, velocity
├── fundamental_features.py  # P/E ratios, analyst consensus, insider
├── vision_features.py    # Chart image embeddings (synthetic)
└── aggregation.py        # Combine all feature types + confidence

models/
├── baselines/            # Logistic, decision tree, historical mean
├── augmented/            # Market + alternative data
├── forecasting/          # ARIMA, ExpSmoothing, RF, XGBoost (7-day)
├── evaluation/           # Benchmark comparison framework
├── explainability/       # SHAP-style feature attribution
└── equity/               # Cross-sectional equity classification

agents/
├── analyst_agent.py      # Rule-based keyword agent (fallback)
├── llm_chat.py           # GPT-4o-mini with pipeline context as RAG
└── tools/
    └── mcp_tools.py      # Structured MCP tool interface

api/
├── main.py               # FastAPI v2.0 forecasting endpoints
└── routes/

pipelines/
├── signals/              # Ticker resolution, market alignment, aggregation
└── market_ingestion/     # Market data normalization utilities

services/
└── go-scraper/           # Go concurrent URL fetcher (goroutines + rate limiting)

observability/            # Run tracking, logging, metrics
tests/                    # Unit + integration tests
docs/                     # Architecture, data contracts, failure modes
```

---

## Fetching Backends

The sidebar offers two data fetching modes:

| Mode | How it works | Advantages | Disadvantages |
|------|-------------|------------|---------------|
| **Python (default)** | Sequential calls via `praw`, `yfinance`, `finvizfinance`, `urllib` | No compilation, full API auth (Reddit OAuth), rich parsing | Sequential I/O, slower for batch |
| **Go (concurrent)** | Compiled Go binary with goroutines + token-bucket rate limiting | 5 parallel workers, 5-10x faster for 20+ URLs, retries with backoff | Requires Go toolchain, no Reddit OAuth |

Go mode falls back to Python automatically for sources where Python-specific libraries are required (yfinance API, finvizfinance parsing).

---

## Chat Agent

The chat interface supports two modes:

- **Keyword mode (default):** Built-in rule-based agent that answers questions about model rankings, forecasts, data sources, confidence, and risks.
- **LLM mode (with OpenAI API key):** Sends all pipeline results as structured context to GPT-4o-mini for free-form Q&A. Supports multi-turn conversation.

Example questions:
- "Which model performed best?"
- "Did alternative data help?"
- "What's the 7-day forecast for this stock?"
- "What are the risks?"
- "Why is the augmented prediction higher than baseline?"

---

## Design Principles

1. **Baseline-first** — market-only models are always the reference point
2. **Alternative data is weak by default** — must prove incremental value
3. **Missing data is information, not noise** — coverage gaps trigger degraded mode
4. **Every feature carries metadata** — support counts, staleness, source reliability
5. **Failure is visible, not hidden** — degraded reasons are surfaced in UI
6. **Reproducibility beats cleverness** — run artifacts are persisted with IDs
7. **No leakage** — all signals from day T, target from day T+1

---

## Failure Handling

The system handles these failure modes gracefully:

- Reddit API rate limit → fall back to public JSON API or skip
- Yahoo News unavailable for small-cap tickers → continue with other sources
- Finviz rate throttle → retry with backoff or skip
- SEC EDGAR filing not available → reduce coverage score
- Stale signals (>7 days old) → mark staleness in features
- Model instability → report degraded with reason codes
- Market holidays → skip non-trading days in alignment

When alternative data coverage falls below threshold, the system serves baseline-only predictions with explicit `degraded_mode` flags and reason codes.

---

## Key Metrics

- **109 tests passing** (unit + integration)
- **6 data sources** (market + 5 alternative)
- **4 value forecasting models** with 7-day trajectories
- **5 direction classification models** (3 baseline + 2 augmented)
- **End-to-end runtime:** seconds to ~2 minutes per ticker
