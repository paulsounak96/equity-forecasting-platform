"""Text-based alternative data ingestion — news, sentiment, social signals.

Properties of text data:
- High noise
- Uneven coverage
- Sentiment drift
- Event-driven spikes

Text data is treated as weak signals, temporally aggregated, never causal.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class TextDocument:
    """One text document (headline, press release, post, etc.)."""
    doc_id: str
    source: str  # "news", "reddit", "earnings", "press_release"
    title: str
    body: str | None = None
    published_at: str | None = None  # ISO datetime
    ticker: str = ""
    url: str | None = None
    language: str = "en"


@dataclass
class TextIngestionResult:
    """Result of text data acquisition."""
    source: str
    ticker: str
    documents_fetched: int
    documents_failed: int
    coverage_start: str | None
    coverage_end: str | None
    staleness_seconds: float
    error: str | None = None

    @property
    def success(self) -> bool:
        return self.documents_fetched > 0 and self.error is None


def fetch_text_signals(
    ticker: str,
    company_name: str,
    lookback_days: int = 30,
    cache_dir: Path | None = None,
) -> tuple[list[TextDocument], TextIngestionResult]:
    """Fetch text-based signals for a company.

    Legacy adapter. Live text is collected by the Reddit and news modules.

    The system is designed so that if this returns empty, the pipeline
    continues with baseline-only forecasting (degraded mode).
    """
    return [], TextIngestionResult(
        source="text_unavailable",
        ticker=ticker,
        documents_fetched=0,
        documents_failed=0,
        coverage_start=None,
        coverage_end=None,
        staleness_seconds=0,
        error="use_reddit_or_news_ingestion",
    )
