# Historical SEC metadata experiment

This is a dated research comparison, separate from the live Streamlit forecast. The pilot was declared before inspecting model results: AAPL, MSFT, AMZN, TSLA, and LOGI. The command uses historical daily prices and SEC filing metadata available on demand; it does not wait for new daily snapshots.

## Inputs and timing

- Period: 2021-12-21 through 2026-12-22. The run on 2026-12-22 used `yfinance` 1.9.0, `pandas_market_calendars` 5.7.2, and scikit-learn 1.10.0. Raw caches and the full machine-readable report are under ignored `data/` paths.
- At 5 p.m. New York time after session T, the target is whether the adjusted close at the next NYSE session exceeds T's adjusted close. This is a retrospective return proxy, not an executable trade price. Market inputs use only through-T adjusted-close returns and volume.
- The [SEC submissions API](https://www.sec.gov/search-filings/edgar-application-programming-interfaces) supplies accession, form, filing date, acceptance timestamp when available, and older submission sidecars. Only exact 10-K, 10-Q, and 8-K forms enter the experiment. Amendments and filing body text do not. This pilot's five-year records were all in each company's main submissions JSON; the sidecar path is implemented and fixture-tested for older periods.
- A filing first enters features at the 5 p.m. cutoff of the first complete NYSE session **after** the later of its filing date and acceptance date. This date-only lag avoids treating a filing as known at midnight. The [SEC notes that dissemination timing can differ from filing dates](https://www.sec.gov/search-filings/edgar-search-assistance/accessing-edgar-data). The code does not claim to reconstruct an exact first-public timestamp.
- The [NYSE calendar](https://www.nyse.com/trade/hours-calendars) supplies holidays and early closes. A 90-calendar-day warmup supports 20-session market and 30-day filing features. Rows with a missing market session or next-session close are dropped; unavailable SEC histories block that ticker's panel rows. A genuine absence of prior filings remains a missing recency value plus an indicator.

Each panel row contains its ticker, session, target session, cutoff, market features, form counts, filing recency, event and missingness flags, accessions in the last 30 days, and the latest filing's acceptance and retrieval timestamps. Retrieval time records when **this run** observed SEC data; it is not historical availability. The current Reddit, Yahoo news, and Finviz snapshots are never copied into this panel.

## Coverage gate

The predeclared engineering gate requires at least 756 paired rows per included ticker, at least three included tickers, and 100 pooled filing-event sessions. All five pilot tickers passed in the 2026-12-22 run. The gate checks feasibility, not statistical power.

| Ticker | Paired rows | 10-K | 10-Q | 8-K | Filing-event sessions | Missing acceptance timestamps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AAPL | 1,255 | 5 | 15 | 41 | 60 | 0 |
| MSFT | 1,255 | 5 | 15 | 46 | 47 | 0 |
| AMZN | 1,255 | 5 | 15 | 52 | 72 | 0 |
| TSLA | 1,255 | 5 | 15 | 59 | 78 | 0 |
| LOGI | 1,255 | 5 | 15 | 44 | 64 | 0 |

The pooled panel has 6,275 rows and 321 filing-event sessions. These are session counts after the conservative lag, not counts of distinct filings.

## Paired test

Three successive test windows follow an expanding training history. Every model uses the same ticker-session rows and test dates; a training row whose next-session target reaches the first test date is purged. Market-only and market-plus-SEC logistic regressions and decision trees share the market features and ticker indicators. The augmented versions add form counts, filing recency, event and missingness indicators. Median imputation and logistic scaling fit on each training fold only. A training-fold historical up-rate is the naive reference. No hyperparameters were selected from these test windows.

| Test window | Rows | Event rows | Historical-rate Brier | Market logistic AUC / Brier | Market + SEC logistic AUC / Brier |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2024-06-21 to 2025-04-23 | 1,050 | 48 | 0.2497 | 0.4895 / 0.2504 | 0.4893 / 0.2509 |
| 2025-04-24 to 2026-02-23 | 1,045 | 59 | 0.2491 | 0.4893 / 0.2493 | 0.4996 / 0.2491 |
| 2026-02-24 to 2026-12-21 | 1,045 | 56 | 0.2497 | 0.5236 / 0.2494 | 0.5296 / 0.2496 |

The logistic AUC differences (SEC minus market) were -0.0002, +0.0103, and +0.0060. Its Brier differences were +0.0005, -0.0002, and +0.0002 (lower is better). The tree variants had nearly identical aggregate metrics; their Brier scores were 0.2527/0.2527, 0.2519/0.2519, and 0.2510/0.2514 for market/SEC. The full report also contains balanced accuracy and event-only diagnostics. Event-only subsets have just 48–59 rows per window, so those diagnostics are especially unstable.

**Conclusion:** this pilot shows no consistent improvement from SEC metadata and no compelling advantage over the historical-rate reference. It establishes a reproducible, time-aware comparison workflow, not predictive lift or a trading signal.

## Reproduce

From the repository root, after `uv pip install -r requirements.txt` in the activated virtual environment:

```powershell
$env:SEC_USER_AGENT = "Your Name your@email.com"
python -m pipelines.phase2 --start 2021-12-21 --end 2026-12-22
```

The command writes `data/phase2/report.json` and `data/phase2/panel.csv`; the raw market and SEC responses stay in ignored caches. A new download can differ if a source revises history. The report records retrieval dates and package versions. SEC requests use a contact identity, a conservative two-request-per-second pace, and stop on access denial. The [SEC API is public and needs no API key](https://www.sec.gov/search-filings/edgar-application-programming-interfaces); [SEC fair-access guidance](https://www.sec.gov/about/developer-resources) still applies.

## Limits

The current-ticker cohort has survivorship and sector-concentration bias. Yahoo prices are an unofficial research feed and adjusted closes can be revised; [yfinance describes its research and personal-use context](https://github.com/ranaroussi/yfinance/blob/main/README.md). SEC's present submissions history may reflect later corrections or removals. The date-only filing lag is conservative but not a recorded first-public timestamp. The NYSE schedule is used for all five US-listed equities. Model probabilities are not calibrated, split differences have no confidence intervals, and there is no transaction-cost or portfolio evaluation. The results should be read as a narrow engineering and modeling audit.
