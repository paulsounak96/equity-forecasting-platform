"""Tests for market alignment — leakage-safe date mapping and feature construction."""
from datetime import datetime, timezone

import pytest

from pipelines.signals.market_alignment import (
    determine_effective_market_date,
    compute_market_features,
    build_aligned_row,
    AlignedFeatureRow,
)


# --- Fixtures ---

TRADING_DATES = [
    "2026-05-27", "2026-05-28", "2026-05-29", "2026-05-30",
    "2026-06-02", "2026-06-03", "2026-06-04", "2026-06-05",
]


def _make_market_rows(n: int = 30) -> list[dict]:
    """Generate n market rows for testing compute_market_features."""
    rows = []
    base_price = 100.0
    import random
    random.seed(42)
    # Generate sequential trading days
    from datetime import date, timedelta
    start = date(2026, 4, 20)
    day = start
    for i in range(n):
        # Skip weekends
        while day.weekday() >= 5:
            day += timedelta(days=1)
        change = random.uniform(-0.02, 0.02)
        base_price *= (1 + change)
        rows.append({
            "date": day.strftime("%Y-%m-%d"),
            "open": round(base_price * 0.99, 2),
            "high": round(base_price * 1.01, 2),
            "low": round(base_price * 0.98, 2),
            "close": round(base_price, 2),
            "volume": random.randint(500000, 2000000),
        })
        day += timedelta(days=1)
    return rows


class TestDetermineEffectiveMarketDate:
    def test_before_market_close_same_day(self):
        """Run at 2PM ET on a trading day → use that trading day."""
        # 2PM ET = 18:00 UTC
        run_time = datetime(2026, 6, 2, 18, 0, tzinfo=timezone.utc)
        result = determine_effective_market_date(run_time, TRADING_DATES)
        assert result == "2026-06-02"

    def test_after_market_close_next_day(self):
        """Run at 5PM ET on a trading day → roll to next trading day."""
        # 5PM ET = 21:00 UTC
        run_time = datetime(2026, 6, 2, 21, 0, tzinfo=timezone.utc)
        result = determine_effective_market_date(run_time, TRADING_DATES)
        assert result == "2026-06-03"

    def test_weekend_rolls_to_monday(self):
        """Run on Saturday → next trading day (Monday)."""
        # Saturday May 31 (not in trading dates)
        run_time = datetime(2026, 5, 31, 15, 0, tzinfo=timezone.utc)
        result = determine_effective_market_date(run_time, TRADING_DATES)
        assert result == "2026-06-02"

    def test_returns_none_if_no_future_date(self):
        """If all trading dates are in the past, return None."""
        run_time = datetime(2026, 6, 10, 12, 0, tzinfo=timezone.utc)
        result = determine_effective_market_date(run_time, TRADING_DATES)
        assert result is None

    def test_empty_trading_dates(self):
        run_time = datetime(2026, 6, 2, 12, 0, tzinfo=timezone.utc)
        result = determine_effective_market_date(run_time, [])
        assert result is None


class TestComputeMarketFeatures:
    def test_returns_dict_with_expected_keys(self):
        rows = _make_market_rows(30)
        target_date = rows[25]["date"]  # Use a date with enough history
        features = compute_market_features(rows, target_date)
        assert features is not None
        assert "ret_1d_lag1" in features
        assert "ret_1d_lag2" in features
        assert "vol_20d" in features
        assert "volume_z_20d" in features

    def test_lagged_returns_are_past_only(self):
        """Lag1 should be the return from the day BEFORE target."""
        rows = _make_market_rows(30)
        target_date = rows[25]["date"]
        features = compute_market_features(rows, target_date)
        assert features is not None
        # ret_1d_lag1 = close[idx-1] / close[idx-2] - 1
        expected_lag1 = rows[24]["close"] / rows[23]["close"] - 1
        assert abs(features["ret_1d_lag1"] - expected_lag1) < 0.0001

    def test_returns_none_for_missing_date(self):
        rows = _make_market_rows(30)
        features = compute_market_features(rows, "2099-01-01")
        assert features is None

    def test_returns_none_for_insufficient_history(self):
        """If target date is too early (< 20 rows), return None."""
        rows = _make_market_rows(30)
        target_date = rows[5]["date"]  # Only 5 rows before this
        features = compute_market_features(rows, target_date)
        assert features is None

    def test_no_forward_leakage(self):
        """Target computed from FUTURE data; features from PAST only."""
        rows = _make_market_rows(30)
        target_date = rows[25]["date"]
        features = compute_market_features(rows, target_date)
        assert features is not None
        # target_return_1d should be close[26]/close[25] - 1
        expected_target = rows[26]["close"] / rows[25]["close"] - 1
        assert abs(features["target_return_1d"] - expected_target) < 0.0001
        # But lag features should not include this future data
        # ret_1d_lag1 is from day 24, which is before day 25
        assert features["ret_1d_lag1"] is not None


class TestBuildAlignedRow:
    def test_creates_aligned_feature_row(self):
        signal_features = {
            "discount_prevalence": 0.3,
            "median_discount_depth": 0.15,
            "unavailable_share": 0.1,
            "category_entropy": 0.8,
            "reviews_7d_per_product": 2.5,
            "reviews_30d_per_product": 8.0,
            "sentiment_skew_30d": 0.4,
            "image_quality_mean": 0.7,
            "signal_confidence_score": 0.85,
        }
        market_features = {
            "ret_1d_lag1": 0.01,
            "ret_1d_lag2": -0.005,
            "ret_1d_lag3": 0.02,
            "ret_1d_lag4": -0.01,
            "ret_1d_lag5": 0.003,
            "vol_20d": 0.02,
            "volume_z_20d": 1.2,
        }
        row = build_aligned_row(
            signal_features=signal_features,
            market_features=market_features,
            ticker="AAPL",
            effective_market_date="2026-06-02",
        )
        assert row["ticker"] == "AAPL"
        assert row["effective_market_date"] == "2026-06-02"
        assert row["ret_1d_lag1"] == 0.01
        assert row["discount_prevalence"] == 0.3
        assert row["signal_confidence_score"] == 0.85
