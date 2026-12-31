import numpy as np
import pandas as pd
import pytest

from models.evaluation.event_volatility import evaluate_event_volatility


def _panel():
    rng = np.random.default_rng(7)
    rows = []
    for i, day in enumerate(pd.date_range("2018-01-05", "2026-12-18", freq="W-FRI")):
        ticker = ("AAPL", "MSFT", "JPM", "XOM")[i % 4]
        item = int(i % 3 == 0)
        prior_vol = 0.012 + 0.003 * rng.random()
        rows.append({
            "ticker": ticker, "sector": "Tech" if i % 4 < 2 else "Other",
            "session": day.date().isoformat(),
            "target_end_session": (day + pd.Timedelta(days=7)).date().isoformat(),
            "realized_vol_5d": prior_vol + 0.004 * item + rng.normal(0, 0.0004),
            "market_return_1d": rng.normal(0, 0.01),
            "market_return_5d": rng.normal(0, 0.02),
            "market_return_20d": rng.normal(0, 0.04),
            "market_vol_5d": prior_vol, "market_vol_20d": prior_vol,
            "market_vol_60d": prior_vol, "market_volume_z_20d": rng.normal(),
            "filing_count": 1, "item_202": item, "item_101": 0,
            "item_502": 0, "item_701": 0, "item_801": 0,
            "item_other": 1 - item,
        })
    return pd.DataFrame(rows)


def test_paired_event_test_purges_boundaries_and_uses_one_holdout():
    report, predictions = evaluate_event_volatility(_panel())
    assert report["development_latest_target"] < report["first_validation_origin"]
    assert report["final_train_latest_target"] < report["first_holdout_origin"]
    assert report["holdout_rows"] == len(predictions)
    assert predictions["session"].min() >= "2025-01-01"
    assert report["paired_month_bootstrap"]["months"] > 12
    assert report["overall"]["market_minus_sec_item_mae"] > 0
    assert report["excluding_item_202"]["rows"] < len(predictions)


def test_event_test_rejects_duplicate_origins():
    panel = _panel()
    with pytest.raises(ValueError, match="Duplicate"):
        evaluate_event_volatility(pd.concat([panel, panel.iloc[[0]]], ignore_index=True))
