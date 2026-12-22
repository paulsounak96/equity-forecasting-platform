# Alternative Data to Equity Forecasting Platform
## Historical design notes (some sections predate the current implementation)
## plan_updated.md

---

## 0. How to Read This Document

This document is intentionally written to be:
- executable by an autonomous coding agent (Claude Code, Copilot, etc.)
- explicit about contracts, boundaries, and responsibilities
- honest about uncertainty, failure, and degraded behavior

This is not a pitch deck.
This is not a research paper.
This is an engineering and modeling execution plan.

If something is underspecified here, it is a bug.

---

## 1. Executive Summary

This project builds an end-to-end **alternative-data-driven equity forecasting platform**.

The system:
- ingests heterogeneous, unreliable signals from **four alternative data sources**: Reddit social sentiment, Yahoo Finance news, Finviz fundamentals/charts, and SEC EDGAR filings
- transforms them into coverage-aware features
- evaluates their incremental predictive value over market baselines
- exposes forecasts, uncertainty, and explanations through a UI
- uses an agentic AI layer (via MCP + RAG) to reason about trust, coverage, and failure

No web scraping of protected sites (e.g., Amazon) is used.
All data sources are accessed via official APIs, free endpoints, or unprotected pages with no CAPTCHA risk.

The central question this platform answers is:

> Given noisy, partially missing alternative data, when does it actually help forecasting, and how do we explain that honestly?

---

## 2. Non-Negotiable User Constraint

The user provides exactly one input:
- a stock ticker or company identifier

The system must return:
- a baseline forecast
- an alternative-data-augmented forecast (when possible)
- uncertainty and coverage indicators
- an explanation of deltas

Target runtime:
- seconds to a few minutes
- never hours or days
- no multi-week data collection assumptions

All architectural choices must respect this constraint.

---

## 3. What This Project Is Demonstrating

This project demonstrates:

- system design under unreliable inputs
- disciplined forecasting evaluation
- feature engineering with explicit support and confidence
- agentic reasoning over system artifacts
- failure-aware product behavior
- senior-level engineering judgment

This project is **not** about:
- scraping at scale
- trading systems
- alpha claims
- shiny dashboards

---

## 4. High-Level System Architecture

Logical flow:

[ UI ]
  |
  v
[ Analyst Agent ]
  |
  v
[ MCP Tool Layer ]
  |
  +--> Market Data Module
  +--> Alternative Data Modules
  +--> Feature Store
  +--> Forecasting Models
  +--> Evaluation + Metadata
  |
  v
[ RAG over System Artifacts ]

Important separation:
- Models generate predictions.
- The agent reasons about which predictions to trust and how to explain them.
- The agent never directly predicts prices.

---

## 5. Design Principles

1. Baseline-first: market-only models are the reference point.
2. Alternative data is exogenous and weak by default.
3. Missing data is information, not noise.
4. Every feature must carry metadata.
5. Failure must be visible, not hidden.
6. Degraded behavior is a valid outcome.
7. Reproducibility beats cleverness.

---

## 6. Repository Structure

alternative-data-equity-forecasting/
├── README.md
├── pyproject.toml
├── go.work
├── .env.example
├── .gitignore
│
├── app.py                # Streamlit UI entry point
│
├── data/
│   ├── raw/             # Per-source raw data (reddit/, news/, filings/, etc.)
│   └── features/
│
├── ingestion/
│   ├── market/          # yfinance OHLCV + index data
│   ├── reddit/          # PRAW: posts, comments, upvotes from r/stocks, r/wallstreetbets
│   ├── news/            # yfinance .news property: headlines + metadata
│   ├── fundamentals/    # Finviz: P/E, EPS, analyst targets, insider activity
│   ├── filings/         # SEC EDGAR: 10-K, 10-Q, 8-K filing text
│   ├── vision/          # Finviz chart images for visual pattern signals
│   └── go_fetcher.py    # Python wrapper for Go concurrent fetcher
│
├── features/
│   ├── market_features.py
│   ├── text_features.py        # sentiment from Reddit + News + SEC
│   ├── social_features.py      # Reddit volume, upvote ratios, post frequency
│   ├── fundamental_features.py # Finviz numeric ratios and analyst consensus
│   ├── vision_features.py      # chart image embeddings from Finviz
│   └── aggregation.py
│
├── models/
│   ├── baselines/
│   ├── augmented/
│   ├── forecasting/     # ARIMA, ExpSmoothing, RandomForest, XGBoost (7-day)
│   ├── evaluation/
│   └── explainability/
│
├── agents/
│   ├── analyst_agent.py # Rule-based keyword agent (fallback)
│   ├── llm_chat.py      # GPT-4o-mini with pipeline context as RAG
│   └── tools/
│       └── mcp_tools.py # Structured MCP tool interface
│
├── api/
│   ├── main.py          # FastAPI v2.0 forecasting API
│   └── routes/
│
├── pipelines/
│   ├── signals/         # Ticker resolution, signal aggregation, market alignment
│   └── market_ingestion/ # Market data normalization utilities
│
├── services/
│   └── go-scraper/      # Go concurrent URL fetcher (goroutines + rate limiting)
│
├── observability/
│   ├── logging.py
│   ├── metrics.py
│   └── runbook.md
│
├── tests/
│   ├── features/
│   ├── models/
│   ├── signals/
│   └── api/
│
└── docs/
    ├── architecture.md
    ├── data_contracts.md
    ├── failure_modes.md
    └── model_benchmarks.md

---

## 7. Data Sources Overview

### 7.1 Market Data (Required)

- OHLCV price history
- index benchmarks
- sector ETFs
- volatility proxies

This data is assumed to be:
- clean
- complete
- cheap
- available historically

Market data anchors the system.

---

### 7.2 Reddit Social Signals

Source: Reddit via PRAW (official API)
Subreddits: r/stocks, r/wallstreetbets, r/investing, r/options

Data collected:
- post titles and body text (sentiment source)
- comment text and volume
- upvote counts and ratios
- post frequency per ticker (mention velocity)
- awards count (engagement proxy)

Access method:
- `praw` / `asyncpraw` library
- Reddit API credentials (free tier: 60 requests/min)
- No CAPTCHA, no anti-bot risk

Properties:
- high noise, meme-driven spikes
- strong event-driven signals (earnings, product launches)
- sentiment drift over time
- coverage varies by ticker popularity

Text data is treated as:
- weak signals requiring volume thresholds
- temporally aggregated (daily windows)
- never causal

---

### 7.3 Yahoo Finance News

Source: yfinance `.news` property (already installed)

Data collected:
- headline text
- publisher name
- publish timestamp
- related tickers
- thumbnail URLs (optional vision input)

Access method:
- `yfinance.Ticker(symbol).news`
- No API key required
- No CAPTCHA, no rate limit concerns

Properties:
- curated by Yahoo (lower noise than Reddit)
- limited historical depth (~30 days)
- biased toward large-cap stocks
- publisher diversity varies

---

### 7.4 Finviz Fundamentals & Charts

Source: Finviz free tier (finviz.com)

Numeric data collected:
- P/E ratio, Forward P/E
- EPS (TTM and next year)
- Analyst target price and consensus rating
- Insider ownership % and transaction volume
- Short float %
- Institutional ownership %
- 52-week high/low distance

Vision data collected:
- Daily chart image (candlestick + volume)
- Used for embedding-based pattern detection

Access method:
- `finvizfinance` library or direct HTTP GET
- No API key required for basic data
- Mild rate limits (1-2 req/sec is safe)
- No CAPTCHA

Properties:
- point-in-time snapshot (not historical series)
- broad coverage across US equities
- analyst consensus is a strong baseline signal
- chart images enable visual pattern features

---

### 7.5 SEC EDGAR Filings

Source: SEC EDGAR (sec.gov)

Data collected:
- 10-K (annual report) text excerpts
- 10-Q (quarterly report) text excerpts
- 8-K (material event) filings
- Filing dates and timestamps
- Risk factor sections (text sentiment)
- MD&A sections (management outlook)

Access method:
- SEC EDGAR full-text search API (free, no auth)
- `edgar` or `sec-api` Python libraries
- Rate limit: 10 requests/sec with User-Agent header
- No CAPTCHA, public data

Properties:
- high-quality, legally mandated text
- sparse (quarterly/annual cadence)
- lagging indicator (filed after events)
- risk factor language changes are predictive
- useful for regime-change detection

---

### 7.6 Vision-Based Alternative Data

Source: Finviz chart images

Usage:
- chart pattern embedding (CNN or pre-trained model)
- visual trend direction signals
- anomaly detection vs historical chart shapes

Vision data is:
- optional (system works without it)
- daily cadence when available
- downweighted relative to text and fundamentals

---

## 8. Ingestion Philosophy

All ingestion modules must:

- support partial failure
- expose coverage metrics
- preserve raw artifacts
- never block downstream execution

Raw data is immutable.
Cleaned data is versioned.

---

## 9. Feature Engineering Contract

Every feature batch must include:

- feature values
- support counts
- missingness indicators
- staleness timestamps
- source reliability score

No feature without metadata is allowed downstream.

---

## 10. Market Feature Specification

Examples:
- lagged returns (1d, 5d, 20d)
- rolling volatility
- volume z-scores
- relative strength vs index

Market features are:
- temporally aligned
- leakage-safe
- always available

---

## 11. Text Feature Specification

From Reddit:
- sentiment mean and variance (post + comment text)
- polarity skew across subreddits
- mention velocity (posts per day mentioning ticker)
- upvote-weighted sentiment
- comment volume z-score

From Yahoo Finance News:
- headline sentiment mean
- publisher diversity score
- recency-weighted sentiment
- news volume (articles per day)

From SEC EDGAR:
- risk factor sentiment delta (vs prior filing)
- MD&A tone score
- filing surprise indicator (8-K frequency)

Text features must include:
- document count (per source)
- time coverage window
- source identifier (reddit / news / sec)
- language/model version

---

## 12. Vision Feature Specification

From Finviz chart images:
- chart pattern embedding (ResNet/EfficientNet features)
- visual trend direction score
- embedding distance from 30-day rolling mean
- anomaly score percentiles

Vision features default to null when chart images are unavailable.

---

## 12a. Fundamental Feature Specification

From Finviz:
- P/E ratio vs sector median
- forward P/E discount/premium
- analyst consensus score (1-5 scale)
- target price upside %
- short interest z-score
- insider net buy/sell ratio
- institutional ownership change

Fundamental features are:
- point-in-time (no lookahead)
- compared to sector baselines
- always available for US large/mid-cap stocks

---

## 13. Feature Aggregation Rules

Aggregation unit:
- company x run_timestamp x market_date

Rules:
- explicit denominators
- minimum support guards
- no silent imputation

---

## 14. Forecasting Targets

Supported tasks:
- next-day return direction
- next-week return direction
- volatility regime classification

Targets are configurable but fixed per experiment.

---

## 15. Baseline Models (Mandatory)

- historical mean
- logistic regression on market features
- simple tree-based classifier

Baselines must be trained first.

---

## 16. Augmented Models

- market + Reddit/News text features
- market + Finviz fundamental features
- market + SEC filing features
- market + vision (chart) features
- market + combined alt data (all sources)

Augmented models must never hide baseline performance.

---

## 17. Model Evaluation Protocol

- rolling time splits
- no random shuffles
- baseline vs augmented comparison

Metrics:
- AUC
- F1
- Brier score
- stability across windows

---

## 18. Incremental Value Framing

The platform answers:

Did alternative data help?
How often?
Under what coverage conditions?

Not:
Is the model accurate in absolute terms?

---

## 19. Explainability Requirements

For every prediction:
- top contributing features
- baseline vs augmented delta
- confidence conditioning on coverage

Explainability must degrade gracefully.

---

## 20. Agentic Layer Overview

The agent is a research analyst assistant.

It:
- queries system tools
- reasons about coverage
- selects explanation depth
- communicates uncertainty

It does not:
- retrain models
- scrape data
- override predictions

---

## 21. MCP Tool Design

Each capability is exposed as a tool.

Examples:
- get_market_features
- get_reddit_signals
- get_news_signals
- get_fundamental_signals
- get_filing_signals
- get_signal_coverage
- run_baseline_forecast
- run_augmented_forecast
- compare_forecasts

All tools:
- return structured outputs
- include metadata
- never raise raw exceptions

---

## 22. RAG Corpus

The RAG index contains:
- model evaluation summaries
- historical explanations
- failure reports
- signal coverage examples

No external web retrieval.

---

## 23. User Interface Requirements

The UI must show:
- baseline forecast
- augmented forecast (if available)
- coverage indicators
- explanation text

The UI must never hang indefinitely.

---

## 24. Degraded Mode

Triggered when:
- coverage below threshold
- alternative data missing
- ingestion failure

Behavior:
- serve baseline forecast
- surface reason codes
- explain degradation

---

## 25. Failure Modes to Model

- Reddit API rate limit exceeded
- Yahoo Finance news unavailable for small-cap tickers
- Finviz temporary rate throttle
- SEC EDGAR filing not yet available for recent quarter
- stale text signals (no new posts in >7 days)
- sparse vision inputs (chart image fetch failure)
- model instability
- market holidays

Failures are first-class citizens.

---

## 26. Observability

Track:
- coverage distributions
- degraded mode frequency
- model latency
- feature completeness

Persist run artifacts.

---

## 27. Reproducibility

Every run records:
- code commit
- config hash
- feature schema version
- random seeds

One command must reproduce results.

---

## 28. Testing Strategy

- ingestion unit tests
- feature contract tests
- leakage tests
- baseline parity tests
- API contract tests

---

## 29. Milestones

Phase 1:
- market pipeline (yfinance OHLCV)
- baseline models (mean, logistic, tree)

Phase 2:
- Reddit ingestion + social features
- Yahoo Finance News ingestion + headline sentiment
- Finviz fundamentals ingestion + ratio features
- SEC EDGAR filing ingestion + filing text features
- Finviz chart vision features
- augmented models (per-source and combined)

Phase 3:
- agent + UI
- observability
- value forecasting (ARIMA, RF, XGBoost, ExpSmoothing)

---

## 30. Definition of Done

- end-to-end run from ticker to explained forecast
- baseline fallback works
- documentation is honest

---

## 31. Final Note

This system is designed to survive contact with reality.
If alternative data helps, it will show.
If it does not, that result is equally valuable.

End of plan.
