import pandas as pd

from models.evaluation.paired_backtest import paired_backtest


def test_paired_splits_share_rows_and_purge_boundary():
    dates = pd.bdate_range("2026-01-01", periods=100)
    rows = []
    for i, day in enumerate(dates[:-1]):
        for ticker in ("AAPL", "MSFT", "AMZN"):
            rows.append({
                "ticker": ticker, "session": day.date().isoformat(),
                "target_session": dates[i + 1].date().isoformat(),
                "target_up": int((i + len(ticker)) % 3 == 0),
                "market_return_1d": i / 1000, "market_return_5d": i / 500,
                "market_return_20d": i / 200, "market_volatility_20d": 0.02,
                "market_volume_z_20d": 0.1, "sec_10k_30d": int(i % 20 == 0),
                "sec_10q_30d": int(i % 15 == 0), "sec_8k_30d": int(i % 7 == 0),
                "sec_days_since_last": None if i < 10 else i % 7,
                "sec_event_session": int(i % 7 == 0),
                "sec_no_prior_filing": int(i < 10),
                "sec_missing_acceptance_30d": 0,
            })
    result = paired_backtest(pd.DataFrame(rows), n_splits=2, min_train_sessions=30)
    assert result["split_count"] == 2
    for split in result["splits"]:
        assert split["train_target_latest"] < split["test_start"]
        assert split["metrics"]["market_logistic"]["n"] == split["metrics"]["market_sec_logistic"]["n"]
        assert split["metrics"]["historical_rate"]["n"] == split["test_rows"]
        assert set(split["augmented_minus_market"]) == {"logistic", "tree"}
