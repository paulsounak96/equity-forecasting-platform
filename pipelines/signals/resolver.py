"""resolver.py — Maps stock ticker to company info for signal ingestion.

This is the entry point for the pipeline: given a ticker, resolve the company
name, associated brands/keywords, and Reddit search terms.

Contract:
    resolve_ticker("AAPL") -> ResolvedTicker(
        ticker="AAPL",
        company="Apple Inc.",
        brands=["Apple", "AirPods", "iPhone", "iPad", "MacBook"],
        reddit_search_terms=["$AAPL", "Apple"],
        subreddits=["stocks", "wallstreetbets", "investing", "options"],
    )
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ResolvedTicker:
    ticker: str
    company: str
    brands: list[str] = field(default_factory=list)
    reddit_search_terms: list[str] = field(default_factory=list)
    subreddits: list[str] = field(default_factory=lambda: [
        "stocks", "wallstreetbets", "investing", "options"
    ])
    # Legacy field — kept for backward compat but no longer used
    category_urls: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Static ticker -> company map
# ---------------------------------------------------------------------------

_TICKER_REGISTRY: dict[str, dict] = {
    "AAPL": {
        "company": "Apple Inc.",
        "brands": ["Apple", "AirPods", "iPhone", "iPad", "MacBook"],
        "reddit_search_terms": ["$AAPL", "Apple", "iPhone", "MacBook"],
    },
    "LOGI": {
        "company": "Logitech International S.A.",
        "brands": ["Logitech", "Logitech G"],
        "reddit_search_terms": ["$LOGI", "Logitech"],
    },
    "SONY": {
        "company": "Sony Group Corporation",
        "brands": ["Sony", "PlayStation"],
        "reddit_search_terms": ["$SONY", "Sony", "PlayStation"],
    },
    "MSFT": {
        "company": "Microsoft Corporation",
        "brands": ["Microsoft", "Windows", "Azure", "Xbox"],
        "reddit_search_terms": ["$MSFT", "Microsoft", "Azure"],
    },
    "GOOGL": {
        "company": "Alphabet Inc.",
        "brands": ["Google", "Alphabet", "YouTube", "Waymo"],
        "reddit_search_terms": ["$GOOGL", "$GOOG", "Google", "Alphabet"],
    },
    "AMZN": {
        "company": "Amazon.com Inc.",
        "brands": ["Amazon", "AWS", "Alexa"],
        "reddit_search_terms": ["$AMZN", "Amazon", "AWS"],
    },
    "TSLA": {
        "company": "Tesla Inc.",
        "brands": ["Tesla", "Model 3", "Model Y"],
        "reddit_search_terms": ["$TSLA", "Tesla", "Elon"],
    },
    "NVDA": {
        "company": "NVIDIA Corporation",
        "brands": ["NVIDIA", "GeForce", "CUDA"],
        "reddit_search_terms": ["$NVDA", "NVIDIA", "Nvidia"],
    },
    "META": {
        "company": "Meta Platforms Inc.",
        "brands": ["Meta", "Facebook", "Instagram", "WhatsApp"],
        "reddit_search_terms": ["$META", "Meta", "Facebook"],
    },
}


def resolve_ticker(ticker: str) -> ResolvedTicker | None:
    """Resolve a ticker symbol to company info.

    Returns None if the ticker is not in the registry.
    """
    ticker = ticker.upper().strip()
    entry = _TICKER_REGISTRY.get(ticker)
    if entry is None:
        return None
    return ResolvedTicker(
        ticker=ticker,
        company=entry["company"],
        brands=list(entry["brands"]),
        reddit_search_terms=entry.get("reddit_search_terms", [f"${ticker}"]),
    )


def supported_tickers() -> list[str]:
    """Return list of supported ticker symbols."""
    return sorted(_TICKER_REGISTRY.keys())


def brand_aliases_for_ticker(ticker: str) -> list[str]:
    """Return lowercase brand aliases for substring matching."""
    entry = _TICKER_REGISTRY.get(ticker.upper().strip())
    if entry is None:
        return []
    return [b.lower() for b in entry["brands"]]
