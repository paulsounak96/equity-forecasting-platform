# SEC 8-K items and post-filing volatility

This study asks a narrower question than the earlier [next-session direction pilot](historical_experiment.md): once we know a company filed an 8-K, does the *type* of disclosure improve a forecast of how much its adjusted close will move over the following five trading sessions? The protocol and cohort were fixed on 2026-12-31 before inspecting this target. The result is negative for the SEC item-code hypothesis. A market-based model did improve over a simple trailing-volatility reference, but that is a separate comparison.

Earnings announcements are a plausible source of post-event volatility; [prior research](https://www.wallstreethorizon.com/upload/SSRN-id3064160.pdf) motivates testing that link. It does not imply an 8-K item label will add information once the announcement and current market state are already known.

## Design

The cohort has 24 current US issuers, four each from information technology (AAPL, MSFT, NVDA, CSCO), consumer discretionary (AMZN, HD, MCD, NKE), health care (JNJ, PFE, UNH, ABBV), financials (JPM, BAC, GS, BLK), energy (XOM, CVX, COP, SLB), and industrials (CAT, DE, UPS, HON). Current companies were chosen for a manageable cross-sector pilot, not to reconstruct an investable historical universe. No ticker was replaced after inspecting outcomes.

The research origin is 5 p.m. New York time on the first *complete* NYSE session after the later of an exact 8-K filing date and its SEC acceptance date. That lag is conservative: SEC filing time is not a guaranteed timestamp for the first public appearance of the underlying news. In particular, Item 2.02 may accompany an earnings announcement made elsewhere. [SEC's 8-K guide](https://www.sec.gov/files/readan8k.pdf) explains the item taxonomy. If multiple 8-Ks become eligible on one ticker-session, their item codes are combined into one event row. Item 9.01, an exhibits label, is excluded from the predictive indicators. Rows with missing item metadata are audited separately, not treated as no event.

The target is the square root of the mean squared daily log adjusted-close return over sessions T+1 through T+5. It is a *daily-scale realized-volatility proxy*, not a return direction or executable trading price. Only complete trailing 60-session and future five-session price windows enter the panel. The target window is read to score the forecast; future values never enter features. The NYSE calendar supplies holidays and early closes. The research origins span 2018-01-01 through 2026-12-22, with a 120-calendar-day warmup. The final origin's five-session target ends later than the last origin date.

Three forecasts use identical event rows:

1. **Persistence:** trailing 20-session realized volatility.
2. **Market/event model:** ridge regression on log volatility using trailing returns, 5/20/60-session volatility, volume anomaly, ticker and calendar controls, and the number of eligible 8-K filings.
3. **SEC-item model:** the same ridge pipeline and rows, plus fixed multi-hot indicators for Items 2.02, 1.01, 5.02, 7.01, 8.01, and other non-9.01 items.

The primary question is model 3 versus model 2. Both know that an 8-K occurred; any change cannot be credited merely to detecting the filing. Each arm selects its ridge penalty from the same fixed grid (0.1, 1, 10, 100) using 2024 validation only, then refits through 2024. Training before validation uses 2018–2023. The final 2025–2026-12-22 holdout is evaluated once. A training row is purged when its five-session target reaches the first validation or holdout origin. Imputation and scaling are fit inside each training pipeline.

The predefined primary metric is mean absolute error (MAE) of the daily-scale realized volatility. Positive *market MAE minus SEC-item MAE* would favor item codes. A paired bootstrap resamples calendar months, with all companies in a month kept together, to approximate uncertainty from common shocks and overlapping five-session targets. The 24 final months make this interval approximate, not a precision guarantee. The success rule required item codes to beat both comparators, an interval above zero, and a positive difference in both holdout years. The persistence comparison, per-sector results, Item 2.02 exclusion, and item-label permutation are supporting diagnostics, not alternate ways to choose a favorable primary result.

## Coverage and measured results

The feasibility gate required at least 18 issuers in five sectors, 500 pre-2025 and 150 held-out events, and at least 90% item-code coverage. All 24 issuers across six sectors passed. There were 2,536 eligible event sessions: 1,986 before 2025 and 550 in the final holdout. No event session lacked item metadata in this run. The 2024 validation had 266 events; 1,719 rows were available for its purged training set. The final fit used 1,985 purged pre-2025 rows. All source requests succeeded. Coverage varied substantially by issuer: XOM had 6 usable event sessions and JPM had 210. This imbalance matters when interpreting pooled metrics.

The measured run was on 2026-12-31 with `yfinance` 1.9.0, scikit-learn 1.10.0, and `pandas_market_calendars` 5.7.2. The ignored machine-readable report records source timestamps and its exact generation time.

| Final holdout, 550 events | MAE, daily volatility in percentage points | RMSE, percentage points |
| --- | ---: | ---: |
| Trailing 20-session persistence | 0.8249 | 1.2821 |
| Market/event ridge | 0.6391 | 1.1191 |
| Market/event + SEC item codes | 0.6436 | 1.1346 |

The market/event model's MAE was 22.5% lower than persistence on the same 550 origins. Its paired MAE reduction was 0.1858 percentage points; a month-block bootstrap interval was approximately **0.0889 to 0.3099 percentage points**. This supports the narrow observation that the fitted market/event model beat this simple persistence reference in this holdout. It does not demonstrate an advantage over stronger volatility models or a trading strategy.

**SEC item codes did not add value.** The SEC-item model had MAE **0.0045 percentage points higher** than the matched market/event model, a 0.7% relative deterioration. The paired reduction interval for adding item codes was approximately **-0.0090 to +0.0003 percentage points**, crossing zero. The item model was worse in both holdout years: its market-minus-item MAE difference was -0.0039 percentage points over 268 events in 2025 and -0.0051 over 282 events in 2026. Three sectors had small positive differences and three negative ones. Excluding Item 2.02 events left 351 rows and a still-negative market-minus-item difference. Permuting item assignments within ticker and year produced a mean item-model MAE of about 0.6424 percentage points, slightly better than the unpermuted 0.6436; that diagnostic gives no support for a useful item-specific mapping.

Both arms selected ridge alpha 100 on 2024 validation. The item arm's validation MAE was slightly lower (0.5018 versus 0.5061 percentage points), but the ordering reversed on the final holdout. This is why the final period was reserved and the validation result was not advertised as lift.

## Interpretation and limits

The result rejects a simple “8-K item labels improve this volatility forecast” story for this cohort, horizon, event lag, feature set, and model. It does not show that filing content, more precise public-release times, or another target could never help. The predeclared test did not add filing body text, XBRL facts, live Reddit/news/Finviz snapshots, or revised alternatives after seeing the holdout.

The cohort consists of current surviving issuers, and sparse issuer histories contribute much less than frequent filers. The 8-K item is a disclosure category, not the sign or magnitude of the news. Some news is public before the SEC submission, while the conservative eligibility lag removes the immediate filing-day reaction. Adjusted Yahoo prices are a research feed and may later be revised. SEC submissions can also be corrected. The date-only eligibility rule does not reconstruct an exact public timestamp. Month-block resampling is a pragmatic uncertainty approximation for correlated, overlapping labels. No portfolio return, transaction-cost, causal, or deployment claim follows from these results.

## Reproduce

In the activated project virtual environment, set a descriptive SEC contact identity and run:

```powershell
$env:SEC_USER_AGENT = "Your Name your@email.com"
python -m pipelines.phase4
```

The command uses the [SEC submissions and ticker data](https://www.sec.gov/search-filings/edgar-application-programming-interfaces) and historical market prices. It writes `data/phase4/panel.csv`, `data/phase4/holdout_predictions.csv`, and `data/phase4/report.json`; `data/` is ignored by Git. The report contains the full cohort audit, per-year and per-sector diagnostics, chosen penalties, timing boundaries, and package versions. It can be rerun from source, but a later pull may differ if upstream historical data changes. [SEC fair-access rules](https://www.sec.gov/about/developer-resources) and [yfinance's usage notice](https://github.com/ranaroussi/yfinance/blob/main/README.md) apply. The Python tests use local fixtures and do not require external APIs.
