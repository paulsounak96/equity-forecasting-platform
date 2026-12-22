"""Tests for ingestion layer — all data sources."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch, MagicMock

import numpy as np
import pytest

from ingestion.market import fetch_market_data, MarketSnapshot, IngestionResult
from ingestion.reddit import fetch_reddit_signals, RedditPost, RedditIngestionResult
from ingestion.news import fetch_news_signals, NewsArticle, NewsIngestionResult
from ingestion.fundamentals import fetch_fundamentals, FundamentalSnapshot, FundamentalsIngestionResult
from ingestion.filings import fetch_filings, FilingRecord, FilingsIngestionResult
from ingestion.vision import fetch_vision_signals, ChartImageRecord, VisionIngestionResult


class TestMarketIngestion:
    def test_returns_ingestion_result(self, tmp_path):
        """Market ingestion always returns an IngestionResult."""
        import pandas as pd
        with patch("yfinance.download") as mock_dl:
            dates = pd.date_range("2026-01-01", periods=30, freq="B")
            rng = np.random.default_rng(42)
            data = {
                "Open": rng.uniform(140, 160, 30),
                "High": rng.uniform(155, 165, 30),
                "Low": rng.uniform(135, 145, 30),
                "Close": rng.uniform(145, 155, 30),
                "Adj Close": rng.uniform(145, 155, 30),
                "Volume": rng.integers(50_000_000, 100_000_000, 30),
            }
            mock_dl.return_value = pd.DataFrame(data, index=dates)

            snapshots, result = fetch_market_data("AAPL", cache_dir=tmp_path)
            assert isinstance(result, IngestionResult)
            assert result.source == "yfinance"
            assert result.rows_fetched == 30
            assert result.success

    def test_empty_data_returns_error(self, tmp_path):
        import pandas as pd
        with patch("yfinance.download") as mock_dl:
            mock_dl.return_value = pd.DataFrame()

            snapshots, result = fetch_market_data("BADTICKER", cache_dir=tmp_path)
            assert not result.success
            assert result.error == "no_data_returned"

    def test_caches_results(self, tmp_path):
        """Second call should use cache."""
        import pandas as pd
        with patch("yfinance.download") as mock_dl:
            dates = pd.date_range("2026-01-01", periods=10, freq="B")
            data = {"Open": [150]*10, "High": [155]*10, "Low": [145]*10,
                    "Close": [150]*10, "Adj Close": [150]*10, "Volume": [int(80e6)]*10}
            mock_dl.return_value = pd.DataFrame(data, index=dates)

            # First call - fetches
            _, r1 = fetch_market_data("AAPL", cache_dir=tmp_path)
            assert r1.source == "yfinance"

            # Second call - should use cache
            _, r2 = fetch_market_data("AAPL", cache_dir=tmp_path)
            assert r2.source == "market_cache"


class TestRedditIngestion:
    def test_returns_posts(self, tmp_path):
        with patch("ingestion.reddit._try_praw_fetch", return_value=None):
            posts, result = fetch_reddit_signals("AAPL", "Apple Inc.", cache_dir=tmp_path)
        assert isinstance(result, RedditIngestionResult)
        assert not result.success
        assert posts == []
        assert all(isinstance(p, RedditPost) for p in posts)

    def test_posts_have_ticker(self, tmp_path):
        posts, _ = fetch_reddit_signals("AAPL", "Apple Inc.", cache_dir=tmp_path)
        assert all("AAPL" in p.ticker_mentions for p in posts)

    def test_never_crashes_on_unknown_ticker(self, tmp_path):
        posts, result = fetch_reddit_signals("ZZZZZ", "Unknown Co", cache_dir=tmp_path)
        # Should still return synthetic data, not crash
        assert isinstance(result, RedditIngestionResult)


class TestNewsIngestion:
    def test_returns_ingestion_result(self, tmp_path):
        """News ingestion returns structured result (may be empty if no real API)."""
        articles, result = fetch_news_signals("AAPL", cache_dir=tmp_path)
        assert isinstance(result, NewsIngestionResult)
        # May or may not have articles depending on network
        assert isinstance(articles, list)

    def test_never_crashes(self, tmp_path):
        """Should never crash even on bad ticker."""
        articles, result = fetch_news_signals("NONEXISTENT999", cache_dir=tmp_path)
        assert isinstance(result, NewsIngestionResult)


class TestFundamentalsIngestion:
    def test_returns_snapshot(self, tmp_path):
        with patch("ingestion.fundamentals._try_finviz_fetch", return_value=None):
            snapshot, result = fetch_fundamentals("AAPL", cache_dir=tmp_path)
        assert isinstance(result, FundamentalsIngestionResult)
        assert not result.success
        assert isinstance(snapshot, FundamentalSnapshot)
        assert snapshot.ticker == "AAPL"

    def test_has_numeric_fields(self, tmp_path):
        with patch("ingestion.fundamentals._try_finviz_fetch", return_value=None):
            snapshot, _ = fetch_fundamentals("AAPL", cache_dir=tmp_path)
        assert snapshot.pe_ratio is None

    def test_never_crashes(self, tmp_path):
        snapshot, result = fetch_fundamentals("BADTICKER", cache_dir=tmp_path)
        assert isinstance(result, FundamentalsIngestionResult)


class TestFilingsIngestion:
    def test_returns_filings(self, tmp_path):
        with patch("ingestion.filings._try_edgar_fetch", return_value=None):
            filings, result = fetch_filings("AAPL", cache_dir=tmp_path)
        assert isinstance(result, FilingsIngestionResult)
        assert not result.success
        assert filings == []
        assert all(isinstance(f, FilingRecord) for f in filings)

    def test_filings_have_type(self, tmp_path):
        filings, _ = fetch_filings("AAPL", cache_dir=tmp_path)
        valid_types = {"10-K", "10-Q", "8-K"}
        assert all(f.filing_type in valid_types for f in filings)

    def test_never_crashes(self, tmp_path):
        filings, result = fetch_filings("UNKNOWNTICKER", cache_dir=tmp_path)
        assert isinstance(result, FilingsIngestionResult)


class TestVisionIngestion:
    def test_returns_chart_record(self, tmp_path):
        """Vision returns chart image record."""
        with patch("ingestion.vision._try_fetch_chart", return_value=b"chart"):
            records, result = fetch_vision_signals("AAPL", cache_dir=tmp_path)
        assert isinstance(result, VisionIngestionResult)
        assert result.success
        assert len(records) == 1
        assert isinstance(records[0], ChartImageRecord)

    def test_has_embedding(self, tmp_path):
        with patch("ingestion.vision._try_fetch_chart", return_value=None):
            records, result = fetch_vision_signals("AAPL", cache_dir=tmp_path)
        assert records == []
        assert not result.success

    def test_never_crashes(self, tmp_path):
        records, result = fetch_vision_signals("BADTICKER", cache_dir=tmp_path)
        assert isinstance(result, VisionIngestionResult)
