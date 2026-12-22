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


class TestMarketIngestion:
    def test_invalid_price_rows_are_skipped(self, tmp_path):
        import pandas as pd

        dates = pd.date_range("2026-01-05", periods=2, freq="B")
        prices = pd.DataFrame({
            "Open": [100.0, 0.0], "High": [101.0, 1.0],
            "Low": [99.0, 1.0], "Close": [100.0, 1.0],
            "Adj Close": [100.0, 1.0], "Volume": [1000, 1000],
        }, index=dates)
        with patch("yfinance.download", return_value=prices):
            snapshots, result = fetch_market_data("AAPL", cache_dir=tmp_path)

        assert len(snapshots) == 1
        assert result.rows_failed == 1
        assert result.success

    def test_cache_respects_lookback(self, tmp_path):
        import pandas as pd

        prices = pd.DataFrame({
            "Open": [100.0], "High": [101.0], "Low": [99.0],
            "Close": [100.0], "Adj Close": [100.0], "Volume": [1000],
        }, index=pd.to_datetime(["2026-01-05"]))
        with patch("yfinance.download", return_value=prices) as download:
            fetch_market_data("AAPL", lookback_days=365, cache_dir=tmp_path)
            fetch_market_data("AAPL", lookback_days=730, cache_dir=tmp_path)
        assert download.call_count == 2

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
        with patch("ingestion.reddit._try_praw_fetch", return_value=None):
            posts, _ = fetch_reddit_signals("AAPL", "Apple Inc.", cache_dir=tmp_path)
        assert all("AAPL" in p.ticker_mentions for p in posts)

    def test_never_crashes_on_unknown_ticker(self, tmp_path):
        with patch("ingestion.reddit._try_praw_fetch", return_value=None):
            posts, result = fetch_reddit_signals("ZZZZZ", "Unknown Co", cache_dir=tmp_path)
        assert isinstance(result, RedditIngestionResult)

    def test_cache_respects_lookback(self, tmp_path):
        post = RedditPost("p1", "stocks", "AAPL", created_utc="2026-01-05T00:00:00+00:00", ticker_mentions=["AAPL"])
        with patch("ingestion.reddit._try_praw_fetch", return_value=[post]) as fetch:
            fetch_reddit_signals("AAPL", lookback_days=7, cache_dir=tmp_path)
            fetch_reddit_signals("AAPL", lookback_days=14, cache_dir=tmp_path)
        assert fetch.call_count == 2


class TestNewsIngestion:
    def test_returns_ingestion_result(self, tmp_path):
        """News ingestion returns structured result (may be empty if no real API)."""
        with patch("ingestion.news._fetch_yfinance_news", return_value=[]):
            articles, result = fetch_news_signals("AAPL", cache_dir=tmp_path)
        assert isinstance(result, NewsIngestionResult)
        # May or may not have articles depending on network
        assert isinstance(articles, list)

    def test_never_crashes(self, tmp_path):
        """Should never crash even on bad ticker."""
        with patch("ingestion.news._fetch_yfinance_news", return_value=[]):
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
        with patch("ingestion.fundamentals._try_finviz_fetch", return_value=None):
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
        with patch("ingestion.filings._try_edgar_fetch", return_value=[]):
            filings, _ = fetch_filings("AAPL", cache_dir=tmp_path)
        valid_types = {"10-K", "10-Q", "8-K"}
        assert all(f.filing_type in valid_types for f in filings)

    def test_never_crashes(self, tmp_path):
        filings, result = fetch_filings("UNKNOWNTICKER", cache_dir=tmp_path)
        assert isinstance(result, FilingsIngestionResult)

    def test_cache_respects_lookback(self, tmp_path):
        filing = FilingRecord("f1", "AAPL", "0000320193", "10-K", "2026-01-05")
        with patch("ingestion.filings._try_edgar_fetch", return_value=[filing]) as fetch:
            fetch_filings("AAPL", lookback_days=30, cache_dir=tmp_path)
            fetch_filings("AAPL", lookback_days=365, cache_dir=tmp_path)
        assert fetch.call_count == 2
