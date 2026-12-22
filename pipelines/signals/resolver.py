"""The small set of tickers supported by the live research view."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ResolvedTicker:
    ticker: str
    company: str


_COMPANIES = {
    "AAPL": "Apple Inc.",
    "AMZN": "Amazon.com Inc.",
    "GOOGL": "Alphabet Inc.",
    "LOGI": "Logitech International S.A.",
    "META": "Meta Platforms Inc.",
    "MSFT": "Microsoft Corporation",
    "NVDA": "NVIDIA Corporation",
    "SONY": "Sony Group Corporation",
    "TSLA": "Tesla Inc.",
}


def resolve_ticker(ticker: str) -> ResolvedTicker | None:
    symbol = ticker.strip().upper()
    company = _COMPANIES.get(symbol)
    return ResolvedTicker(symbol, company) if company else None


def supported_tickers() -> list[str]:
    return sorted(_COMPANIES)
