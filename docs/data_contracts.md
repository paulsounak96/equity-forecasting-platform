# Data contracts

## Market snapshot

`ingestion.market.MarketSnapshot` holds ticker, trading date, OHLC, adjusted close, and volume. The `yfinance` adapter caches an array of snapshots under `data/raw/market/` with `fetched_at` metadata.

## Alternative source snapshots

`RedditPost`, `NewsArticle`, `FundamentalSnapshot`, and `FilingRecord` are source records. Each adapter returns records plus an ingestion result with source name, counts, staleness, and an error. An unavailable source returns no observed records. Finviz returns a snapshot with missing numeric fields when unavailable. Only caches marked with a real source are reused by the Reddit, Finviz, and SEC adapters.

## Feature batches

Feature batches under `features/` carry numeric values and `FeatureMetadata` with support count, missingness, staleness timestamp, a source-reliability field, and source name. The reliability field is a support/availability heuristic, not a measured probability of correctness. `pipelines.research_snapshot.ResearchSnapshot` combines source summaries for one live run. This is not a historical point-in-time training row.

## Required historical panel

`pipelines.historical_panel.PanelRow` holds ticker, market session, next-session target, 5 p.m. New York cutoff, market and SEC features, filing accessions, latest acceptance and retrieval timestamps, and missingness indicators. `pipelines.phase2` builds this panel only after both source histories succeed for a ticker. Filing metadata first becomes eligible at the first complete NYSE session after its filing and acceptance dates. Retrieval time records this run's observation, not historical availability. See [historical_experiment.md](historical_experiment.md) for the protocol and limits.

The separate `pipelines.event_volatility.EventRow` holds a ticker's eligible 8-K event session, its five-session target end, trailing market features, fixed item indicators, the realized-volatility target, and filing provenance. Missing item metadata remains missing; an event with incomplete item metadata is audited and excluded from the paired item-code test. See [event_volatility_experiment.md](event_volatility_experiment.md).
