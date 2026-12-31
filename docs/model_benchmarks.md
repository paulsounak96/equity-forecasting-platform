# Model benchmarks

The dated SEC metadata pilot and paired out-of-sample comparison are described in [historical_experiment.md](historical_experiment.md). Its small, mixed differences do not support a stable alternative-data lift claim. Current Reddit, news, and Finviz snapshots remain outside historical training.

The later [8-K event-volatility experiment](event_volatility_experiment.md) tested item-code information on 550 held-out events. A market/event model beat simple trailing-volatility persistence, but SEC item codes did not improve the matched model. This is a separate target and cohort from the direction pilot.

ARIMA, exponential smoothing, Random Forest, and XGBoost value forecasts in the app remain separate market-only prototypes. Their holdout protocols differ, so their displayed errors are not a fair model ranking.
