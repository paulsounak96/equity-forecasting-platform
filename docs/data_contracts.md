# Data Contracts

## Cleaned Product Record

- url: string, required
- canonical_url: string, optional pre-dedup and required post-dedup
- parsed.title: string | null
- parsed.price_normalized: number | null
- parsed.currency: string
- parsed.rating: number | null
- parsed.review_count: integer | null
- parsed.selector_version: string, required
- parsed.parse_warnings: array[string], required

Compatibility policy: additive optional fields are allowed; breaking changes require contract version increment.

---

## Price History Record (`data/cleaned/price_history.jsonl`)

One row per scrape event (not deduplicated).

- canonical_url: string, required
- scraped_at: ISO-8601 datetime string, required
- price: number | null
- review_count: integer | null
- rating: number | null
- title: string | null

---

## Product-Company Daily Record (`data/features/product_company_daily.jsonl`)

One row per (canonical_url, calendar date).  Multiple scrapes on the same day
are collapsed to the last-seen value.

- date: "YYYY-MM-DD", required
- canonical_url: string, required
- brand: string, required
- ticker: string, required
- price: number | null
- price_delta_pct: number | null  — (price_t / price_{t-1}) - 1
- review_count: integer | null
- rating: number | null

Only products that resolve to a ticker via brand_mapping.py are emitted.

---

## Company-Day Signal Record (`data/features/company_signals.jsonl`)

**Primary schema boundary.** Keyed on (ticker, date).  Downstream equity
models consume only this table — individual product identity is not visible.

- ticker: string, required
- date: "YYYY-MM-DD", required
- n_products: integer
- avg_price_delta_pct: number | null
- median_price_delta_pct: number | null
- n_price_changes: integer
- review_count_total: integer | null
- review_momentum_3d: number | null  — (review_count_t / review_count_{t-3}) - 1
- avg_rating: number | null
- discount_flag: integer (0 or 1)

Compatibility policy: same as Cleaned Product Record.

---

## Equity Feature Record (`data/features/equity_features.jsonl`)

One row per (ticker, trading day T+1).  Alternative-data signals are from trading day T
(one-day lag enforced by temporal_alignment.py).

- ticker: string, required
- date: "YYYY-MM-DD"  — trading day T+1, the forecast target date
- signal_date: "YYYY-MM-DD"  — trading day T, when alternative signal was observed
- open, high, low, close, volume: number | null
- return_1d: number | null  — (close_t / close_{t-1}) - 1
- return_5d: number | null
- volatility_20d: number | null  — rolling 20-day std of daily returns
- sig_n_products: integer | null
- sig_avg_price_delta_pct: number | null
- sig_median_price_delta_pct: number | null
- sig_n_price_changes: integer | null
- sig_review_count_total: integer | null
- sig_review_momentum_3d: number | null
- sig_avg_rating: number | null
- sig_discount_flag: integer | null

**Leakage invariant**: all `sig_*` fields reflect observations from
`signal_date` (day T), never from `date` (day T+1).  This invariant is
enforced in `pipelines/aggregation/temporal_alignment.py` and verified in
the feature leakage checklist in model governance.

---

## Market OHLCV Record (`market_data/raw/prices/{TICKER}.jsonl`)

Append-only.  Split and dividend-adjusted by yfinance (`auto_adjust=True`).

- ticker: string, required
- date: "YYYY-MM-DD", required
- open, high, low, close: number | null
- volume: number | null
- fetched_at: ISO-8601 datetime string
