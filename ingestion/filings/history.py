"""Dated SEC submission metadata for the historical research panel."""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from ingestion.filings import _TICKER_TO_CIK


FORMS = {"10-K", "10-Q", "8-K"}
_SIDECAR = re.compile(r"CIK\d{10}-submissions-\d{3}\.json\Z")
_EMAIL = re.compile(r"\S+@\S+\.\S+")


@dataclass(frozen=True)
class Submission:
    ticker: str
    cik: str
    accession: str
    form: str
    filing_date: str
    acceptance_datetime: str | None
    report_date: str | None
    primary_document: str | None
    source_file: str
    retrieved_at: str
    items: tuple[str, ...] | None = None


def parse_submissions(payload: dict, ticker: str, cik: str, source_file: str,
                      retrieved_at: str, start: date, end: date) -> list[Submission]:
    """Read SEC's parallel filing arrays, rejecting truncated mandatory columns."""
    if "-submissions-" in source_file:
        columns = payload
    else:
        filings = payload.get("filings")
        columns = filings.get("recent") if isinstance(filings, dict) else None
    if not isinstance(columns, dict):
        raise ValueError(f"Missing filing columns in {source_file}")
    required = ("accessionNumber", "form", "filingDate")
    if any(not isinstance(columns.get(name), list) for name in required):
        raise ValueError(f"Missing mandatory filing column in {source_file}")
    n = len(columns["accessionNumber"])
    if any(len(columns[name]) != n for name in required):
        raise ValueError(f"Unequal mandatory filing columns in {source_file}")

    records = []
    for i in range(n):
        form = columns["form"][i]
        if form not in FORMS:
            continue
        filed = date.fromisoformat(columns["filingDate"][i])
        if not start <= filed <= end:
            continue
        accession = columns["accessionNumber"][i]
        if not isinstance(accession, str) or not re.fullmatch(r"\d{10}-\d{2}-\d{6}", accession):
            raise ValueError(f"Invalid accession in {source_file}")

        def optional(name: str) -> str | None:
            values = columns.get(name, [])
            value = values[i] if isinstance(values, list) and i < len(values) else None
            return value if isinstance(value, str) and value else None

        item_text = optional("items")
        records.append(Submission(
            ticker=ticker, cik=cik, accession=accession, form=form,
            filing_date=filed.isoformat(), acceptance_datetime=optional("acceptanceDateTime"),
            report_date=optional("reportDate"), primary_document=optional("primaryDocument"),
            source_file=source_file, retrieved_at=retrieved_at,
            items=tuple(part.strip() for part in item_text.split(",") if part.strip())
            if item_text else None,
        ))
    return records


def _read_url(url: str, user_agent: str) -> dict:
    request = urllib.request.Request(url, headers={"User-Agent": user_agent, "Accept": "application/json"})
    with urllib.request.urlopen(request, timeout=15) as response:
        raw = response.read(10_000_001)
    if len(raw) > 10_000_000:
        raise ValueError("SEC response exceeds 10 MB")
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("SEC response is not an object")
    return data


def _cached_json(name: str, url: str, cache_dir: Path, user_agent: str,
                 max_age: timedelta) -> tuple[dict, str]:
    cache_file = cache_dir / f"{name}.cache.json"
    if cache_file.exists():
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            fetched_at = datetime.fromisoformat(cached["fetched_at"])
            age = datetime.now(timezone.utc) - fetched_at
            if timedelta(0) <= age < max_age and isinstance(cached["payload"], dict):
                return cached["payload"], cached["fetched_at"]
        except (OSError, ValueError, KeyError, TypeError):
            pass

    time.sleep(0.5)  # Sequential requests stay comfortably below SEC's public limit.
    try:
        payload = _read_url(url, user_agent)
    except urllib.error.HTTPError as exc:
        if exc.code in (403, 429):
            raise RuntimeError(f"SEC access denied ({exc.code}); stop and check access policy") from exc
        raise RuntimeError(f"SEC request failed ({exc.code})") from exc
    fetched_at = datetime.now(timezone.utc).isoformat()
    cache_file.write_text(json.dumps({"fetched_at": fetched_at, "payload": payload}), encoding="utf-8")
    return payload, fetched_at


def fetch_submission_history(ticker: str, start: date, end: date,
                             cache_dir: Path = Path("data/raw/sec_history"),
                             cik: str | None = None) -> list[Submission]:
    """Fetch recent submissions and overlapping older sidecars, without a row cap."""
    ticker = ticker.upper()
    cik = cik or _TICKER_TO_CIK.get(ticker)
    if cik is None or not re.fullmatch(r"\d{10}", cik):
        raise ValueError(f"No CIK mapping for {ticker}")
    if end < start:
        raise ValueError("end precedes start")
    user_agent = os.environ.get("SEC_USER_AGENT", "")
    if not _EMAIL.search(user_agent):
        raise RuntimeError("Set SEC_USER_AGENT to a descriptive name and real contact email")
    cache_dir = cache_dir / ticker
    cache_dir.mkdir(parents=True, exist_ok=True)

    main_name = f"CIK{cik}.json"
    main, retrieved_at = _cached_json(main_name, f"https://data.sec.gov/submissions/{main_name}",
                                     cache_dir, user_agent, timedelta(days=1))
    records = parse_submissions(main, ticker, cik, main_name, retrieved_at, start, end)
    sidecars = main["filings"].get("files", [])
    if not isinstance(sidecars, list):
        raise ValueError("SEC sidecar descriptor list is invalid")
    for descriptor in sidecars:
        if not isinstance(descriptor, dict):
            raise ValueError("SEC sidecar descriptor is invalid")
        name = descriptor.get("name", "")
        if not _SIDECAR.fullmatch(name) or not name.startswith(f"CIK{cik}-"):
            raise ValueError("Unexpected SEC sidecar filename")
        if descriptor.get("filingTo", "9999-12-31") < start.isoformat():
            continue
        if descriptor.get("filingFrom", "0001-01-01") > end.isoformat():
            continue
        payload, retrieved_at = _cached_json(
            name, f"https://data.sec.gov/submissions/{name}", cache_dir,
            user_agent, timedelta(days=30),
        )
        records.extend(parse_submissions(payload, ticker, cik, name, retrieved_at, start, end))

    by_accession = {record.accession: record for record in records}
    return sorted(by_accession.values(), key=lambda row: (row.filing_date, row.accession))


def fetch_ticker_cik_map(cache_dir: Path = Path("data/raw/sec_history")) -> tuple[dict[str, str], str]:
    """Resolve the fixed research cohort from the SEC's current ticker file."""
    user_agent = os.environ.get("SEC_USER_AGENT", "")
    if not _EMAIL.search(user_agent):
        raise RuntimeError("Set SEC_USER_AGENT to a descriptive name and real contact email")
    cache_dir.mkdir(parents=True, exist_ok=True)
    payload, retrieved_at = _cached_json(
        "company_tickers", "https://www.sec.gov/files/company_tickers.json",
        cache_dir, user_agent, timedelta(days=1),
    )
    mapping = {}
    for entry in payload.values():
        if not isinstance(entry, dict):
            continue
        ticker, cik = entry.get("ticker"), entry.get("cik_str")
        if isinstance(ticker, str) and isinstance(cik, int) and cik > 0:
            mapping[ticker.upper()] = f"{cik:010d}"
    if not mapping:
        raise ValueError("SEC ticker file has no usable mappings")
    return mapping, retrieved_at
