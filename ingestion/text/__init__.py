"""Text-based alternative data ingestion — news, sentiment, social signals.

Properties of text data:
- High noise
- Uneven coverage
- Sentiment drift
- Event-driven spikes

Text data is treated as weak signals, temporally aggregated, never causal.
"""
from __future__ import annotations

import json
import logging
import hashlib
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

logger = logging.getLogger(__name__)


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

    In v1, this generates synthetic news headlines based on market context.
    In production, this would connect to news APIs, Reddit, or earnings transcripts.

    The system is designed so that if this returns empty, the pipeline
    continues with baseline-only forecasting (degraded mode).
    """
    if cache_dir is None:
        cache_dir = Path("data/raw/text")
    cache_dir.mkdir(parents=True, exist_ok=True)

    now = datetime.now(timezone.utc)
    cache_file = cache_dir / f"{ticker.upper()}_text.json"

    # Check cache (valid for 1 hour)
    if cache_file.exists():
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            cached_at = datetime.fromisoformat(cached["fetched_at"])
            if (now - cached_at).total_seconds() < 3600:
                docs = [TextDocument(**d) for d in cached["documents"]]
                return docs, TextIngestionResult(
                    source="text_cache",
                    ticker=ticker,
                    documents_fetched=len(docs),
                    documents_failed=0,
                    coverage_start=cached["documents"][0]["published_at"] if cached["documents"] else None,
                    coverage_end=cached["documents"][-1]["published_at"] if cached["documents"] else None,
                    staleness_seconds=(now - cached_at).total_seconds(),
                )
        except (json.JSONDecodeError, KeyError, TypeError):
            pass

    # V1: Generate synthetic text documents based on company
    # This simulates what a real news API would return
    documents = _generate_synthetic_headlines(ticker, company_name, lookback_days, now)

    # Cache
    if documents:
        payload = {
            "fetched_at": now.isoformat(),
            "ticker": ticker,
            "documents": [asdict(d) for d in documents],
        }
        cache_file.write_text(json.dumps(payload), encoding="utf-8")

    return documents, TextIngestionResult(
        source="synthetic_headlines",
        ticker=ticker,
        documents_fetched=len(documents),
        documents_failed=0,
        coverage_start=documents[0].published_at if documents else None,
        coverage_end=documents[-1].published_at if documents else None,
        staleness_seconds=0,
    )


def _generate_synthetic_headlines(
    ticker: str,
    company_name: str,
    lookback_days: int,
    now: datetime,
) -> list[TextDocument]:
    """Generate synthetic news headlines for demonstration.

    Uses deterministic seeding so results are reproducible per ticker.
    Sentiment distribution reflects typical market news patterns:
    ~40% positive, ~30% neutral, ~30% negative.
    """
    import numpy as np

    seed = int(hashlib.md5(ticker.encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)

    positive_templates = [
        f"{company_name} reports strong quarterly earnings, beats analyst estimates",
        f"{company_name} announces new product line expansion",
        f"Analyst upgrades {company_name} stock to 'Buy' rating",
        f"{company_name} market share grows in key segment",
        f"{company_name} signs major partnership deal",
        f"Consumer demand surges for {company_name} products",
        f"{company_name} innovation pipeline shows promise, analysts say",
    ]
    negative_templates = [
        f"{company_name} faces supply chain disruptions",
        f"Analyst downgrades {company_name} citing competition concerns",
        f"{company_name} misses revenue expectations for Q2",
        f"Consumer complaints rise for {company_name} products",
        f"{company_name} faces regulatory scrutiny",
        f"Market share losses reported at {company_name}",
    ]
    neutral_templates = [
        f"{company_name} announces leadership transition",
        f"{company_name} to present at industry conference next week",
        f"Sector rotation impacts {company_name} along with peers",
        f"{company_name} files routine SEC disclosure",
        f"Industry report mentions {company_name} among peers",
    ]

    n_docs = rng.integers(15, 40)
    documents = []

    for i in range(n_docs):
        days_ago = int(rng.integers(0, lookback_days))
        pub_date = (now - timedelta(days=days_ago)).isoformat()

        sentiment_roll = rng.random()
        if sentiment_roll < 0.4:
            title = rng.choice(positive_templates)
            source = rng.choice(["reuters", "bloomberg", "cnbc"])
        elif sentiment_roll < 0.7:
            title = rng.choice(neutral_templates)
            source = rng.choice(["sec_filing", "pr_newswire", "industry_report"])
        else:
            title = rng.choice(negative_templates)
            source = rng.choice(["reuters", "wsj", "financial_times"])

        doc_id = hashlib.md5(f"{ticker}_{i}_{title}".encode()).hexdigest()[:12]
        documents.append(TextDocument(
            doc_id=doc_id,
            source=source,
            title=title,
            published_at=pub_date,
            ticker=ticker.upper(),
        ))

    # Sort by date
    documents.sort(key=lambda d: d.published_at or "")
    return documents
