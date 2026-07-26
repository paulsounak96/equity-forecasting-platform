"""Tests for cross-sectional signal modules.

Tests cover:
  - Formula correctness for each core signal
  - Denominator guards and low-support flags
  - Recency window boundary behavior (7d/30d cutoffs)
  - Aggregation contract output shape
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from pipelines.signals.demand_signals import (
    MIN_SUPPORT_AVAILABILITY,
    MIN_SUPPORT_DISCOUNT,
    compute_demand_signals,
)
from pipelines.signals.sentiment_signals import compute_sentiment_signals
from pipelines.signals.vision_signals import compute_vision_signals
from pipelines.signals.aggregation import (
    aggregate_company_signals,
    compute_confidence_score,
    signal_vector_to_feature_row,
)
from pipelines.signals.resolver import resolve_ticker, supported_tickers
from tests.signals import make_test_products, make_test_reviews


# ── Resolver Tests ───────────────────────────────────────────────────────────


class TestResolver:
    def test_supported_tickers_not_empty(self):
        assert len(supported_tickers()) >= 3

    def test_resolve_known_ticker(self):
        result = resolve_ticker("AAPL")
        assert result is not None
        assert result.ticker == "AAPL"
        assert result.company == "Apple Inc."
        assert "Apple" in result.brands
        assert len(result.reddit_search_terms) > 0

    def test_resolve_unknown_ticker(self):
        assert resolve_ticker("FAKE") is None

    def test_case_insensitive(self):
        assert resolve_ticker("aapl") is not None
        assert resolve_ticker("  AAPL  ") is not None


# ── Demand Signal Tests ──────────────────────────────────────────────────────


class TestDemandSignals:
    def test_discount_prevalence_formula(self):
        products = make_test_products()
        signals = compute_demand_signals(products)

        # Products with both list_price and (sale_price or current_price):
        # B001: list=100, sale=80 (discounted)
        # B002: list=200, sale=150 (discounted)
        # B003: list=50, sale=50 (not discounted)
        # B004: list=30, sale=None but current_price=30 (not discounted: 30 == 30)
        # B006: list=300, sale=210 (discounted)
        # B005: list=None → excluded
        # products_with_both_prices = 5, discounted = 3
        assert signals.discount_support_count == 5
        assert signals.discount_prevalence == 3 / 5  # 0.6

    def test_median_discount_depth_formula(self):
        products = make_test_products()
        signals = compute_demand_signals(products)

        # Depths: B001=(100-80)/100=0.2, B002=(200-150)/200=0.25, B006=(300-210)/300=0.3
        # Median of [0.2, 0.25, 0.3] = 0.25
        assert signals.median_discount_depth == 0.25

    def test_availability_proxy(self):
        products = make_test_products()
        signals = compute_demand_signals(products)

        # Products with availability text: B001-B006 (all 6)
        # Unavailable: B004 ("Currently unavailable"), B006 ("Out of stock")
        assert signals.availability_support_count == 6
        assert signals.unavailable_share == 2 / 6

    def test_category_diversity(self):
        products = make_test_products()
        signals = compute_demand_signals(products)

        # Categories: Electronics(2), Accessories(2), Audio(2)
        assert signals.active_category_count == 3
        assert signals.top_category_share == 2 / 6

        # Uniform distribution → entropy should be high (close to 1.0)
        assert signals.normalized_entropy_over_categories is not None
        assert signals.normalized_entropy_over_categories > 0.9  # Near-uniform

    def test_low_support_discount_guard(self):
        """When fewer than MIN_SUPPORT products have both prices, flag is set."""
        products = [
            {"product_id": "X1", "list_price": 100, "sale_price": 80, "availability": "", "category_path": ""},
            {"product_id": "X2", "list_price": None, "sale_price": None, "availability": "", "category_path": ""},
        ]
        signals = compute_demand_signals(products)
        assert signals.discount_low_support is True
        assert signals.discount_prevalence is None

    def test_empty_products(self):
        signals = compute_demand_signals([])
        assert signals.total_products == 0
        assert signals.discount_low_support is True


# ── Sentiment Signal Tests ───────────────────────────────────────────────────


class TestSentimentSignals:
    def test_review_velocity_7d(self):
        run_ts = datetime(2024, 6, 15, 12, 0, 0, tzinfo=timezone.utc)
        reviews = make_test_reviews(run_ts)
        signals = compute_sentiment_signals(reviews, run_ts, total_products=6)

        # Within 7d of run_ts: R001 (2d ago), R002 (5d ago) = 2 reviews
        assert signals.reviews_7d_count == 2
        assert signals.reviews_7d_per_product == 2 / 6

    def test_review_velocity_30d(self):
        run_ts = datetime(2024, 6, 15, 12, 0, 0, tzinfo=timezone.utc)
        reviews = make_test_reviews(run_ts)
        signals = compute_sentiment_signals(reviews, run_ts, total_products=6)

        # Within 30d: R001(2d), R002(5d), R003(10d), R004(15d), R005(20d), R006(25d) = 6
        assert signals.reviews_30d_count == 6

    def test_sentiment_skew(self):
        run_ts = datetime(2024, 6, 15, 12, 0, 0, tzinfo=timezone.utc)
        reviews = make_test_reviews(run_ts)
        signals = compute_sentiment_signals(reviews, run_ts, total_products=6)

        # In 30d window: ratings [5, 4, 3, 1, 5, 4]
        # positive (>=4): 4, negative (<=2): 1, neutral: 1
        # skew = (4 - 1) / 6 = 0.5
        assert signals.sentiment_skew_30d == pytest.approx(0.5, abs=0.01)

    def test_missing_dates_flag(self):
        run_ts = datetime(2024, 6, 15, 12, 0, 0, tzinfo=timezone.utc)
        # All reviews without dates
        reviews = [
            {"review_id": "R1", "review_date": None, "star_rating": 5.0},
            {"review_id": "R2", "review_date": None, "star_rating": 4.0},
            {"review_id": "R3", "review_date": None, "star_rating": 3.0},
            {"review_id": "R4", "review_date": None, "star_rating": 2.0},
        ]
        signals = compute_sentiment_signals(reviews, run_ts, total_products=5)
        assert signals.review_dates_missing is True
        assert signals.reviews_7d_count == 0

    def test_low_support_sentiment(self):
        run_ts = datetime(2024, 6, 15, 12, 0, 0, tzinfo=timezone.utc)
        reviews = [
            {"review_id": "R1", "review_date": (run_ts - timedelta(days=1)).isoformat(), "star_rating": 5.0},
        ]
        signals = compute_sentiment_signals(reviews, run_ts, total_products=5)
        assert signals.sentiment_low_support is True


# ── Vision Signal Tests ──────────────────────────────────────────────────────


class TestVisionSignals:
    def test_image_quality_scores(self):
        products = make_test_products()
        signals = compute_vision_signals(products)

        # All 6 products have image_count, so vision_support_count = 6
        assert signals.vision_support_count == 6
        assert signals.vision_low_support is False
        assert signals.image_quality_mean is not None
        assert 0.0 <= signals.image_quality_mean <= 1.0

    def test_image_count_median(self):
        products = make_test_products()
        signals = compute_vision_signals(products)

        # Image counts: 6, 2, 4, 1, 3, 5 → sorted: 1, 2, 3, 4, 5, 6 → median = 3.5
        assert signals.image_count_median == 3.5

    def test_low_support_vision(self):
        products = [{"product_id": "X1"}]  # No image info
        signals = compute_vision_signals(products)
        assert signals.vision_low_support is True


# ── Aggregation Tests ────────────────────────────────────────────────────────


class TestAggregation:
    def test_full_aggregation(self):
        run_ts = datetime(2024, 6, 15, 12, 0, 0, tzinfo=timezone.utc)
        products = make_test_products()
        reviews = make_test_reviews(run_ts)

        vector = aggregate_company_signals(
            ticker="AAPL",
            run_id="test-001",
            run_timestamp=run_ts,
            effective_market_date="2024-06-14",
            products=products,
            reviews=reviews,
            scrape_attempted=10,
            scrape_succeeded=6,
        )

        assert vector.ticker == "AAPL"
        assert vector.run_id == "test-001"
        assert vector.discount_prevalence is not None
        assert vector.reliability.signal_confidence_score > 0

    def test_feature_row_output(self):
        run_ts = datetime(2024, 6, 15, 12, 0, 0, tzinfo=timezone.utc)
        products = make_test_products()
        reviews = make_test_reviews(run_ts)

        vector = aggregate_company_signals(
            ticker="AAPL",
            run_id="test-002",
            run_timestamp=run_ts,
            effective_market_date="2024-06-14",
            products=products,
            reviews=reviews,
            scrape_attempted=10,
            scrape_succeeded=6,
        )

        row = signal_vector_to_feature_row(vector)
        assert "ticker" in row
        assert "discount_prevalence" in row
        assert "signal_confidence_score" in row
        assert row["ticker"] == "AAPL"

    def test_confidence_increases_with_coverage(self):
        """Higher coverage should increase confidence score."""
        from pipelines.signals.demand_signals import DemandSignals
        from pipelines.signals.sentiment_signals import SentimentSignals
        from pipelines.signals.vision_signals import VisionSignals

        demand = DemandSignals(discount_support_count=10, discount_low_support=False)
        sentiment = SentimentSignals(sentiment_sample_size=20, sentiment_low_support=False)
        vision = VisionSignals(vision_support_count=10, vision_low_support=False)

        score_high = compute_confidence_score(demand, sentiment, vision, 0.95)
        score_low = compute_confidence_score(demand, sentiment, vision, 0.3)

        assert score_high > score_low
