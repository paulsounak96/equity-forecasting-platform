"""Tests for the feature engineering layer — contract tests per Section 28."""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pytest

from features.market_features import FeatureMetadata, MarketFeatureBatch, compute_market_features
from features.text_features import TextFeatureBatch, compute_text_features, _score_sentiment
from features.vision_features import VisionFeatureBatch, compute_vision_features
from features.social_features import SocialFeatureBatch, compute_social_features
from features.fundamental_features import FundamentalFeatureBatch, compute_fundamental_features
from features.aggregation import AggregatedFeatureRow, aggregate_features
from ingestion.market import MarketSnapshot
from ingestion.reddit import RedditPost
from ingestion.news import NewsArticle
from ingestion.fundamentals import FundamentalSnapshot
from ingestion.vision import ChartImageRecord


# ═══════════════════════════════════════════════════════════════════════════════
# Feature Metadata Contract Tests
# ═══════════════════════════════════════════════════════════════════════════════

class TestFeatureMetadataContract:
    """Every feature batch MUST include metadata (Section 9)."""

    def test_market_batch_has_metadata(self):
        snapshots = _make_market_snapshots(30)
        batch = compute_market_features(snapshots, snapshots[-1].date)
        assert isinstance(batch.metadata, FeatureMetadata)
        assert batch.metadata.support_count > 0
        assert batch.metadata.source_name == "yfinance"

    def test_text_batch_has_metadata(self):
        posts = _make_reddit_posts(10)
        batch = compute_text_features(effective_date="2026-06-30", reddit_posts=posts)
        assert isinstance(batch.metadata, FeatureMetadata)
        assert batch.metadata.support_count > 0

    def test_vision_batch_has_metadata(self):
        records = [ChartImageRecord(
            image_id="chart1", ticker="AAPL",
            source_url="https://finviz.com/chart.ashx?t=AAPL",
            embedding=[0.1] * 32,
        )]
        batch = compute_vision_features(records, "2026-06-30")
        assert isinstance(batch.metadata, FeatureMetadata)
        assert batch.metadata.support_count == 1

    def test_social_batch_has_metadata(self):
        posts = _make_reddit_posts(10)
        batch = compute_social_features(posts, "2026-06-30")
        assert isinstance(batch.metadata, FeatureMetadata)
        assert batch.metadata.support_count > 0

    def test_fundamental_batch_has_metadata(self):
        snapshot = _make_fundamental_snapshot()
        batch = compute_fundamental_features(snapshot, "2026-06-30")
        assert isinstance(batch.metadata, FeatureMetadata)
        assert batch.metadata.support_count > 0

    def test_empty_input_still_has_metadata(self):
        batch = compute_text_features(effective_date="2026-06-30")
        assert batch.metadata.support_count == 0
        assert batch.metadata.missingness.get("no_documents") is True
        assert batch.metadata.source_reliability == 0.0


# ═══════════════════════════════════════════════════════════════════════════════
# Market Features Tests
# ═══════════════════════════════════════════════════════════════════════════════

class TestMarketFeatures:
    def test_computes_lagged_returns(self):
        snapshots = _make_market_snapshots(30)
        batch = compute_market_features(snapshots, snapshots[-1].date)
        assert batch.ret_1d_lag1 is not None
        assert batch.ret_1d_lag2 is not None

    def test_computes_volatility(self):
        snapshots = _make_market_snapshots(30)
        batch = compute_market_features(snapshots, snapshots[-1].date)
        assert batch.vol_20d is not None
        assert batch.vol_20d >= 0

    def test_computes_volume_zscore(self):
        snapshots = _make_market_snapshots(30)
        batch = compute_market_features(snapshots, snapshots[-1].date)
        assert batch.volume_z_20d is not None

    def test_insufficient_data_sets_missingness(self):
        snapshots = _make_market_snapshots(3)
        batch = compute_market_features(snapshots, snapshots[-1].date)
        assert batch.metadata.missingness.get("insufficient_history") is True

    def test_leakage_safe_filters_future_data(self):
        snapshots = _make_market_snapshots(30)
        # Effective date is 10 days before end
        mid_date = snapshots[19].date
        batch = compute_market_features(snapshots, mid_date)
        # Should still work but with fewer data points
        assert batch.metadata.support_count <= 20

    def test_to_dict_returns_all_keys(self):
        snapshots = _make_market_snapshots(30)
        batch = compute_market_features(snapshots, snapshots[-1].date)
        d = batch.to_dict()
        assert "ret_1d_lag1" in d
        assert "vol_20d" in d
        assert "volume_z_20d" in d


# ═══════════════════════════════════════════════════════════════════════════════
# Text Features Tests
# ═══════════════════════════════════════════════════════════════════════════════

class TestTextFeatures:
    def test_sentiment_scoring(self):
        assert _score_sentiment("Company beats expectations") > 0
        assert _score_sentiment("Company misses revenue target") < 0
        assert _score_sentiment("Company files SEC document") == 0

    def test_computes_sentiment_mean(self):
        posts = _make_reddit_posts(20)
        batch = compute_text_features(effective_date="2026-06-30", reddit_posts=posts)
        assert batch.sentiment_mean is not None
        assert -1 <= batch.sentiment_mean <= 1

    def test_computes_polarity_skew(self):
        posts = _make_reddit_posts(20)
        batch = compute_text_features(effective_date="2026-06-30", reddit_posts=posts)
        assert batch.polarity_skew is not None
        assert -1 <= batch.polarity_skew <= 1

    def test_recency_weighting(self):
        posts = _make_reddit_posts(20)
        batch = compute_text_features(effective_date="2026-06-30", reddit_posts=posts)
        assert batch.recency_weighted_sentiment is not None

    def test_empty_docs_marks_missing(self):
        batch = compute_text_features(effective_date="2026-06-30")
        assert batch.metadata.missingness.get("no_documents") is True
        assert batch.metadata.source_reliability == 0.0

    def test_to_dict_prefixed(self):
        posts = _make_reddit_posts(20)
        batch = compute_text_features(effective_date="2026-06-30", reddit_posts=posts)
        d = batch.to_dict()
        assert all(k.startswith("text_") for k in d.keys())

    def test_multi_source_combines(self):
        posts = _make_reddit_posts(10)
        articles = _make_news_articles(5)
        batch = compute_text_features(
            effective_date="2026-06-30",
            reddit_posts=posts,
            news_articles=articles,
        )
        assert batch.reddit_doc_count > 0
        assert batch.news_doc_count > 0


# ═══════════════════════════════════════════════════════════════════════════════
# Vision Features Tests
# ═══════════════════════════════════════════════════════════════════════════════

class TestVisionFeatures:
    def test_computes_embedding_features(self):
        records = [ChartImageRecord(
            image_id="chart1", ticker="AAPL",
            source_url="https://finviz.com/chart.ashx?t=AAPL",
            embedding=[0.1] * 32,
        )]
        batch = compute_vision_features(records, "2026-06-30")
        assert batch.embedding_mean is not None
        assert batch.visual_trend_score is not None
        assert batch.chart_available is True

    def test_empty_records_marks_missing(self):
        batch = compute_vision_features([], "2026-06-30")
        assert batch.metadata.missingness.get("no_charts") is True
        assert batch.chart_available is False

    def test_to_dict_prefixed(self):
        records = [ChartImageRecord(
            image_id="chart1", ticker="AAPL",
            source_url="https://finviz.com/chart.ashx?t=AAPL",
            embedding=[0.05] * 32,
        )]
        batch = compute_vision_features(records, "2026-06-30")
        d = batch.to_dict()
        assert all(k.startswith("vision_") for k in d.keys())


# ═══════════════════════════════════════════════════════════════════════════════
# Social Features Tests
# ═══════════════════════════════════════════════════════════════════════════════

class TestSocialFeatures:
    def test_computes_volume_signals(self):
        posts = _make_reddit_posts(30)
        batch = compute_social_features(posts, "2026-06-30")
        assert batch.posts_per_day_7d is not None
        assert batch.posts_per_day_14d is not None

    def test_computes_engagement(self):
        posts = _make_reddit_posts(30)
        batch = compute_social_features(posts, "2026-06-30")
        assert batch.mean_score is not None
        assert batch.mean_score > 0

    def test_empty_posts_marks_missing(self):
        batch = compute_social_features([], "2026-06-30")
        assert batch.metadata.missingness.get("no_posts") is True

    def test_to_dict_prefixed(self):
        posts = _make_reddit_posts(20)
        batch = compute_social_features(posts, "2026-06-30")
        d = batch.to_dict()
        assert all(k.startswith("social_") for k in d.keys())


# ═══════════════════════════════════════════════════════════════════════════════
# Fundamental Features Tests
# ═══════════════════════════════════════════════════════════════════════════════

class TestFundamentalFeatures:
    def test_computes_pe_vs_sector(self):
        snapshot = _make_fundamental_snapshot()
        batch = compute_fundamental_features(snapshot, "2026-06-30")
        assert batch.pe_vs_sector is not None

    def test_computes_target_upside(self):
        snapshot = _make_fundamental_snapshot()
        batch = compute_fundamental_features(snapshot, "2026-06-30")
        assert batch.target_price_upside_pct is not None

    def test_to_dict_prefixed(self):
        snapshot = _make_fundamental_snapshot()
        batch = compute_fundamental_features(snapshot, "2026-06-30")
        d = batch.to_dict()
        assert all(k.startswith("fund_") for k in d.keys())


# ═══════════════════════════════════════════════════════════════════════════════
# Aggregation Tests
# ═══════════════════════════════════════════════════════════════════════════════

class TestAggregation:
    def test_full_aggregation(self):
        now = datetime.now(timezone.utc)
        market = MarketFeatureBatch(ticker="AAPL", effective_date="2026-06-30",
                                    ret_1d_lag1=0.01, vol_20d=0.02)
        market.metadata = FeatureMetadata(support_count=250, source_reliability=1.0, source_name="yfinance")

        row = aggregate_features("AAPL", "run1", now, "2026-06-30", market=market)
        assert row.total_sources_with_data >= 1
        assert row.overall_confidence > 0

    def test_degraded_when_no_market(self):
        now = datetime.now(timezone.utc)
        row = aggregate_features("AAPL", "run1", now, "2026-06-30", market=None)
        assert "insufficient_market_data" in row.degraded_reasons

    def test_market_feature_dict(self):
        now = datetime.now(timezone.utc)
        market = MarketFeatureBatch(ticker="AAPL", effective_date="2026-06-30",
                                    ret_1d_lag1=0.01, vol_20d=0.02)
        market.metadata = FeatureMetadata(support_count=250, source_reliability=1.0, source_name="yfinance")

        row = aggregate_features("AAPL", "run1", now, "2026-06-30", market=market)
        d = row.market_feature_dict()
        assert "ret_1d_lag1" in d
        assert d["ret_1d_lag1"] == 0.01

    def test_alternative_feature_dict_empty_when_no_alt(self):
        now = datetime.now(timezone.utc)
        market = MarketFeatureBatch(ticker="AAPL", effective_date="2026-06-30")
        market.metadata = FeatureMetadata(support_count=250, source_reliability=1.0, source_name="yfinance")

        row = aggregate_features("AAPL", "run1", now, "2026-06-30", market=market)
        alt = row.alternative_feature_dict()
        # All None
        assert all(v is None for v in alt.values())


# ═══════════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _make_market_snapshots(n: int) -> list[MarketSnapshot]:
    """Generate n days of synthetic market data."""
    rng = np.random.default_rng(42)
    price = 150.0
    snapshots = []
    for i in range(n):
        ret = rng.normal(0.001, 0.02)
        price *= (1 + ret)
        date = f"2026-{6:02d}-{max(1, i+1):02d}" if i < 28 else f"2026-07-{i-27:02d}"
        snapshots.append(MarketSnapshot(
            ticker="AAPL", date=date,
            open=price * 0.998, high=price * 1.01, low=price * 0.99,
            close=price, adj_close=price,
            volume=int(rng.integers(50_000_000, 100_000_000)),
        ))
    return snapshots


def _make_reddit_posts(n: int) -> list[RedditPost]:
    """Generate n Reddit posts for testing."""
    from datetime import timedelta
    now = datetime(2026, 6, 30, tzinfo=timezone.utc)
    titles = [
        "$AAPL looking strong today, breakout incoming?",
        "Apple beats earnings expectations again",
        "Puts on Apple. Competition is eating their lunch",
        "What's everyone's price target for $AAPL?",
        "Apple faces supply chain concerns",
    ]
    posts = []
    for i in range(n):
        created = (now - timedelta(days=i % 12)).isoformat()
        posts.append(RedditPost(
            post_id=f"post_{i}",
            subreddit="stocks" if i % 2 == 0 else "wallstreetbets",
            title=titles[i % len(titles)],
            score=100 + i * 50,
            upvote_ratio=0.85,
            num_comments=20 + i * 5,
            awards_count=i % 3,
            created_utc=created,
            ticker_mentions=["AAPL"],
        ))
    return posts


def _make_news_articles(n: int) -> list[NewsArticle]:
    """Generate n news articles for testing."""
    from datetime import timedelta
    now = datetime(2026, 6, 30, tzinfo=timezone.utc)
    titles = [
        "Apple reports strong quarterly earnings",
        "Analyst upgrades Apple stock to Buy",
        "Apple faces new regulatory challenges",
    ]
    articles = []
    for i in range(n):
        pub = (now - timedelta(days=i * 3)).isoformat()
        articles.append(NewsArticle(
            article_id=f"art_{i}",
            title=titles[i % len(titles)],
            publisher="Reuters" if i % 2 == 0 else "Bloomberg",
            published_at=pub,
            ticker="AAPL",
        ))
    return articles


def _make_fundamental_snapshot() -> FundamentalSnapshot:
    """Generate a fundamental snapshot for testing."""
    return FundamentalSnapshot(
        ticker="AAPL",
        fetched_at="2026-06-30T12:00:00+00:00",
        pe_ratio=28.5,
        forward_pe=24.0,
        peg_ratio=1.8,
        eps_ttm=6.5,
        eps_next_year=7.2,
        target_price=220.0,
        analyst_recommendation=2.0,
        insider_ownership_pct=5.2,
        institutional_ownership_pct=72.0,
        short_float_pct=3.5,
        price_current=195.0,
        week_52_high=210.0,
        week_52_low=155.0,
    )
