"""SEC EDGAR filing ingestion — 10-K, 10-Q, 8-K text excerpts.

Source: SEC EDGAR (sec.gov), public data.
Access: Free API, no auth (just User-Agent header required).
Rate limit: 10 requests/sec. No CAPTCHA.

If SEC fetch fails, falls back to synthetic filing data.
"""
from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

# CIK lookup for common tickers (subset — would be a larger registry in prod)
_TICKER_TO_CIK = {
    "AAPL": "0000320193",
    "MSFT": "0000789019",
    "GOOGL": "0001652044",
    "AMZN": "0001018724",
    "META": "0001326801",
    "TSLA": "0001318605",
    "NVDA": "0001045810",
    "LOGI": "0001032975",
    "SONY": "0000313838",
}


@dataclass
class FilingRecord:
    """One SEC filing record."""
    filing_id: str
    ticker: str
    cik: str
    filing_type: str  # "10-K", "10-Q", "8-K"
    filed_date: str  # YYYY-MM-DD
    period_of_report: str | None = None
    title: str = ""
    risk_factors_excerpt: str | None = None
    mda_excerpt: str | None = None  # Management Discussion & Analysis
    url: str | None = None


@dataclass
class FilingsIngestionResult:
    """Result of SEC EDGAR data acquisition."""
    source: str
    ticker: str
    filings_fetched: int
    filings_failed: int
    coverage_start: str | None = None
    coverage_end: str | None = None
    staleness_seconds: float = 0.0
    error: str | None = None

    @property
    def success(self) -> bool:
        return self.filings_fetched > 0 and self.error is None


def fetch_filings(
    ticker: str,
    lookback_days: int = 365,
    cache_dir: Path | None = None,
) -> tuple[list[FilingRecord], FilingsIngestionResult]:
    """Fetch recent SEC filings for a ticker.

    Tries EDGAR API first; on failure, falls back to synthetic filing data.
    Never crashes.
    """
    if cache_dir is None:
        cache_dir = Path("data/raw/filings")
    cache_dir.mkdir(parents=True, exist_ok=True)

    now = datetime.now(timezone.utc)
    cache_file = cache_dir / f"{ticker.upper()}_filings.json"

    # Check cache (valid for 24 hours — filings change infrequently)
    if cache_file.exists():
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            cached_at = datetime.fromisoformat(cached["fetched_at"])
            if (now - cached_at).total_seconds() < 24 * 3600:
                filings = [FilingRecord(**f) for f in cached["filings"]]
                return filings, FilingsIngestionResult(
                    source="filings_cache",
                    ticker=ticker,
                    filings_fetched=len(filings),
                    filings_failed=0,
                    coverage_start=filings[0].filed_date if filings else None,
                    coverage_end=filings[-1].filed_date if filings else None,
                    staleness_seconds=(now - cached_at).total_seconds(),
                )
        except (json.JSONDecodeError, KeyError, TypeError):
            pass

    # Try real EDGAR fetch
    cik = _TICKER_TO_CIK.get(ticker.upper())
    filings = None
    if cik:
        filings = _try_edgar_fetch(ticker, cik, lookback_days)

    if filings is None:
        filings = _generate_synthetic_filings(ticker, lookback_days, now)
        source = "filings_synthetic"
    else:
        source = "sec_edgar"

    # Cache
    if filings:
        payload = {
            "fetched_at": now.isoformat(),
            "ticker": ticker.upper(),
            "filings": [asdict(f) for f in filings],
        }
        try:
            cache_file.write_text(json.dumps(payload, default=str), encoding="utf-8")
        except OSError:
            pass

    return filings, FilingsIngestionResult(
        source=source,
        ticker=ticker,
        filings_fetched=len(filings),
        filings_failed=0,
        coverage_start=filings[0].filed_date if filings else None,
        coverage_end=filings[-1].filed_date if filings else None,
        staleness_seconds=0,
    )


def _try_edgar_fetch(
    ticker: str,
    cik: str,
    lookback_days: int,
) -> list[FilingRecord] | None:
    """Attempt to fetch from SEC EDGAR. Returns None on failure."""
    try:
        import urllib.request
        import urllib.error

        url = f"https://data.sec.gov/submissions/CIK{cik}.json"
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "EquityForecasting research@example.com"},
        )

        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        recent = data.get("filings", {}).get("recent", {})
        forms = recent.get("form", [])
        dates = recent.get("filingDate", [])
        accessions = recent.get("accessionNumber", [])
        primary_docs = recent.get("primaryDocument", [])

        cutoff = (datetime.now(timezone.utc) - timedelta(days=lookback_days)).strftime("%Y-%m-%d")
        filings: list[FilingRecord] = []

        for i, (form, date, acc) in enumerate(zip(forms, dates, accessions)):
            if date < cutoff:
                continue
            if form not in ("10-K", "10-Q", "8-K"):
                continue

            filing_url = f"https://www.sec.gov/Archives/edgar/data/{cik.lstrip('0')}/{acc.replace('-', '')}/{primary_docs[i] if i < len(primary_docs) else ''}"
            filing_id = hashlib.md5(f"{ticker}_{acc}".encode()).hexdigest()[:12]

            filings.append(FilingRecord(
                filing_id=filing_id,
                ticker=ticker.upper(),
                cik=cik,
                filing_type=form,
                filed_date=date,
                title=f"{ticker} {form} filed {date}",
                url=filing_url,
            ))

            if len(filings) >= 10:
                break

        return filings if filings else None

    except (ImportError, urllib.error.URLError, OSError, json.JSONDecodeError) as e:
        logger.warning(f"EDGAR fetch failed for {ticker}: {e}")
        return None
    except Exception as e:
        logger.warning(f"EDGAR fetch unexpected error for {ticker}: {e}")
        return None


def _generate_synthetic_filings(
    ticker: str,
    lookback_days: int,
    now: datetime,
) -> list[FilingRecord]:
    """Generate synthetic SEC filing records for demonstration."""
    import numpy as np

    seed = int(hashlib.md5(f"sec_{ticker}".encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)

    risk_excerpts = [
        "We face intense competition in our markets and may not be able to maintain our competitive position.",
        "Our business could be adversely affected by changes in global economic conditions.",
        "We are subject to complex and evolving regulations regarding privacy and data protection.",
        "Supply chain disruptions could materially impact our operations and financial results.",
        "Changes in consumer preferences could reduce demand for our products and services.",
    ]
    mda_excerpts = [
        "Revenue increased 12% year-over-year driven by strong demand in our core segments.",
        "We continue to invest in research and development to maintain our technological leadership.",
        "Operating margins expanded due to operational efficiencies and favorable product mix.",
        "We expect continued growth in the coming quarter supported by new product launches.",
        "Market conditions remain challenging but we are positioned well for long-term growth.",
    ]

    filings = []
    # Generate 2-4 filings in the lookback period
    n_filings = int(rng.integers(2, 5))

    for i in range(n_filings):
        days_ago = int(rng.integers(30, min(lookback_days, 365)))
        filed_date = (now - timedelta(days=days_ago)).strftime("%Y-%m-%d")

        form_type = rng.choice(["10-K", "10-Q", "10-Q", "8-K"])  # Q more common
        filing_id = hashlib.md5(f"{ticker}_{i}_{filed_date}".encode()).hexdigest()[:12]

        filings.append(FilingRecord(
            filing_id=filing_id,
            ticker=ticker.upper(),
            cik=_TICKER_TO_CIK.get(ticker.upper(), "0000000000"),
            filing_type=form_type,
            filed_date=filed_date,
            title=f"{ticker} {form_type} filed {filed_date}",
            risk_factors_excerpt=rng.choice(risk_excerpts),
            mda_excerpt=rng.choice(mda_excerpts),
        ))

    filings.sort(key=lambda f: f.filed_date)
    return filings
