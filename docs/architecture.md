# Architecture

## Alternative Data to Equity Signal Pipeline

Alternative data signals are treated as exogenous features for equity forecasting, not
as direct predictors of stock prices.  Causality is explicitly not claimed.

### Data Flow

```
ingestion/
  market/        → yfinance OHLCV + index benchmarks
  reddit/        → PRAW: posts, comments, upvotes
  news/          → yfinance .news: headlines + metadata
  fundamentals/  → Finviz: P/E, EPS, analyst targets, short float
  filings/       → SEC EDGAR: 10-K, 10-Q, 8-K text
  vision/        → Finviz chart images (synthetic embeddings)
                         ↓
features/
  market_features.py       (lagged returns, volatility, volume z-scores)
  text_features.py         (sentiment from Reddit + News + SEC)
  social_features.py       (post volume, upvote ratios, mention velocity)
  fundamental_features.py  (P/E ratios, analyst consensus, insider activity)
  vision_features.py       (chart pattern embeddings)
  aggregation.py           (combine all feature types)
                         ↓
models/
  baselines/     (logistic regression, decision tree, historical mean)
  augmented/     (market + alternative data models)
  forecasting/   (ARIMA, ExpSmoothing, RandomForest, XGBoost — 7-day)
  evaluation/    (benchmark comparisons, metrics)
  explainability/ (SHAP-style feature attribution)
                         ↓
agents/
  analyst_agent.py  (rule-based reasoning over predictions)
  llm_chat.py       (GPT-4o-mini with pipeline context as RAG)
  tools/mcp_tools.py (structured tool interface)
```

### Key Design Decisions

- **Leakage invariant**: all alternative-data signals are from trading day T;
  the forecast target is return on day T+1.  This invariant is enforced in
  `market_alignment.py` and verified by temporal alignment checks.

- **Honest lift measurement**: every augmented model is compared against its
  corresponding market-only baseline trained on the identical split.  Lift
  is reported in RMSE reduction.

- **Forward-fill policy**: alternative-data signals are forward-filled over trading
  days with no data (holidays, source downtime).  Gaps longer than 5 trading
  days trigger degraded mode.

- **Graceful degradation**: when alternative data coverage is below threshold,
  the system serves baseline-only predictions with explicit degraded_mode flags.

