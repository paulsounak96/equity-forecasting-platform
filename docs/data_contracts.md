# Data contracts

## Market snapshot

`ingestion.market.MarketSnapshot` holds ticker, trading date, OHLC, adjusted close, and volume. The `yfinance` adapter caches an array of snapshots under `data/raw/market/` with `fetched_at` metadata.

## Alternative source snapshots

`RedditPost`, `NewsArticle`, `FundamentalSnapshot`, and `FilingRecord` are source records. Each adapter returns records plus an ingestion result with source name, counts, staleness, and an error. An unavailable source returns no observed records. Finviz returns a snapshot with missing numeric fields when unavailable. Only caches marked with a real source are reused by the Reddit, Finviz, and SEC adapters.

## Feature batches

Feature batches under `features/` carry numeric values and `FeatureMetadata` with support count, missingness, staleness timestamp, source reliability, and source name. `features.aggregation.AggregatedFeatureRow` combines them for a single run. This is a current-run snapshot, not a historical point-in-time training row.

## Required historical panel

For an augmented backtest, each row must have a ticker, market date, prediction cutoff timestamp, source observation timestamp, feature values, missingness flags, and next-session target. Every source observation used in a row must have been available by that row's cutoff. The current repo does not yet produce this panel.
