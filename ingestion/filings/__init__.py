"""SEC EDGAR filing metadata ingestion — 10-K, 10-Q, and 8-K.

Source: SEC EDGAR (sec.gov), public data.
Access: Free API, no auth (just User-Agent header required).
Requests identify the caller and should follow SEC access guidance.

On SEC fetch failure, returns no filings.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
from dataclasses import asdict, dataclass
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

    Uses the EDGAR submissions API.
    Never crashes.
    """
    if lookback_days < 1:
        raise ValueError("lookback_days must be positive")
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
            age = (now - cached_at).total_seconds()
            if (cached.get("source") == "sec_edgar"
                    and cached.get("ticker") == ticker.upper()
                    and cached.get("lookback_days") == lookback_days
                    and 0 <= age < 24 * 3600):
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
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            pass

    # Try real EDGAR fetch
    cik = _TICKER_TO_CIK.get(ticker.upper())
    filings = None
    if cik:
        filings = _try_edgar_fetch(ticker, cik, lookback_days)

    source = "sec_edgar" if filings is not None else "filings_unavailable"
    filings = filings or []

    # Cache
    if filings:
        payload = {
            "fetched_at": now.isoformat(),
            "source": source,
            "ticker": ticker.upper(),
            "lookback_days": lookback_days,
            "filings": [asdict(f) for f in filings],
        }
        try:
            cache_file.write_text(json.dumps(payload, default=str), encoding="utf-8")
        except OSError:
            pass

    error = None
    if not filings:
        error = "filings_unavailable" if os.environ.get("SEC_USER_AGENT") else "sec_user_agent_missing"

    return filings, FilingsIngestionResult(
        source=source,
        ticker=ticker,
        filings_fetched=len(filings),
        filings_failed=0,
        coverage_start=filings[0].filed_date if filings else None,
        coverage_end=filings[-1].filed_date if filings else None,
        staleness_seconds=0,
        error=error,
    )


def _try_edgar_fetch(
    ticker: str,
    cik: str,
    lookback_days: int,
) -> list[FilingRecord] | None:
    """Attempt to fetch from SEC EDGAR. Returns None on failure."""
    try:
        import os
        import urllib.request
        import urllib.error

        user_agent = os.environ.get("SEC_USER_AGENT")
        if not user_agent:
            logger.info("SEC_USER_AGENT is required for EDGAR requests")
            return None

        url = f"https://data.sec.gov/submissions/CIK{cik}.json"
        req = urllib.request.Request(
            url,
            headers={"User-Agent": user_agent},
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
