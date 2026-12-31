"""Offline checks for source availability and news publication times."""
from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace

from ingestion.market import IngestionResult, MarketSnapshot, _exclusive_market_end
from ingestion.news import _parse_news_item
from pipelines import research_snapshot


def test_news_item_requires_a_real_publication_time():
    nested = {
        "id": "story-1",
        "content": {
            "title": "Company reports results",
            "pubDate": "2026-06-02T12:15:00Z",
            "provider": {"displayName": "Example Wire"},
            "clickThroughUrl": {"url": "https://example.org/story"},
        },
    }
    article = _parse_news_item("AAPL", nested)
    assert article is not None
    assert article.published_at == "2026-06-02T12:15:00+00:00"
    assert article.publisher == "Example Wire"
    assert _parse_news_item("AAPL", {"content": {"title": "Undated"}}) is None


def test_market_history_stops_at_new_york_cutoff_across_dst():
    for before, after, date in (
        ("2026-06-02T20:59:00+00:00", "2026-06-02T21:00:00+00:00", "2026-06-02"),
        ("2026-12-22T21:59:00+00:00", "2026-12-22T22:00:00+00:00", "2026-12-22"),
    ):
        assert _exclusive_market_end(datetime.fromisoformat(before)) == date
        assert _exclusive_market_end(datetime.fromisoformat(after)) > date


def test_snapshot_keeps_missing_sources_missing(monkeypatch):
    market = [MarketSnapshot("AAPL", f"2026-01-{day:02d}", 100, 101, 99, 100, 100, 1000)
              for day in range(1, 4)]
    ingestion = IngestionResult("fixture", "AAPL", 3, 0, market[0].date, market[-1].date, 0)
    monkeypatch.setattr(research_snapshot, "fetch_market_data", lambda ticker: (market, ingestion))
    monkeypatch.setattr(research_snapshot, "run_baseline_forecast", lambda *args, **kwargs: {"success": False, "error": "short_history"})
    monkeypatch.setattr(research_snapshot, "compare_value_forecasts", lambda *args, **kwargs: None)
    unavailable = SimpleNamespace(success=False, source="unavailable", error="no_credentials")
    monkeypatch.setattr(research_snapshot, "fetch_reddit_signals", lambda *args: ([], unavailable))
    monkeypatch.setattr(research_snapshot, "fetch_news_signals", lambda *args: ([], unavailable))
    monkeypatch.setattr(research_snapshot, "fetch_fundamentals", lambda *args: (_raise(), None))
    monkeypatch.setattr(research_snapshot, "fetch_filings", lambda *args: ([], unavailable))

    snapshot = research_snapshot.build_research_snapshot("AAPL")
    assert all(source.status == "unavailable" for source in snapshot.sources)
    assert all(source.count == 0 for source in snapshot.sources)
    assert snapshot.sources[2].error == "blocked"
    assert snapshot.market_ingestion.source == "fixture"


def _raise():
    raise RuntimeError("blocked")
