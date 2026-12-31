"""Event rows for the fixed 8-K volatility study."""
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import date, datetime, time

import numpy as np
import pandas as pd

from ingestion.filings.history import Submission
from ingestion.market import MarketSnapshot
from pipelines.historical_panel import NEW_YORK, eligible_session


ITEM_CODES = ("2.02", "1.01", "5.02", "7.01", "8.01")


@dataclass(frozen=True)
class EventRow:
    ticker: str
    sector: str
    session: str
    target_end_session: str
    cutoff_at: str
    realized_vol_5d: float
    market_return_1d: float
    market_return_5d: float
    market_return_20d: float
    market_vol_5d: float
    market_vol_20d: float
    market_vol_60d: float
    market_volume_z_20d: float
    filing_count: int
    item_202: int
    item_101: int
    item_502: int
    item_701: int
    item_801: int
    item_other: int
    accessions: str
    filing_items: str
    latest_acceptance_datetime: str | None
    latest_retrieved_at: str


def build_event_panel(
    ticker: str,
    sector: str,
    market: list[MarketSnapshot],
    filings: list[Submission],
    schedule: pd.DataFrame,
    start: date,
    end: date,
) -> tuple[list[EventRow], dict[str, int]]:
    """Keep 8-K events with complete trailing and five-session future prices.

    Future closes are read only for the label. None of the market features below
    uses a price after the origin session.
    """
    sessions = [stamp.date() for stamp in schedule.index]
    if sessions != sorted(set(sessions)):
        raise ValueError("Exchange sessions must be unique and ordered")
    if any(row.ticker.upper() != ticker.upper() for row in market):
        raise ValueError("Market ticker mismatch")
    if any(row.ticker.upper() != ticker.upper() for row in filings):
        raise ValueError("Filing ticker mismatch")
    prices = {date.fromisoformat(row.date): row for row in market}
    if len(prices) != len(market):
        raise ValueError("Duplicate market session")

    events: dict[date, list[Submission]] = defaultdict(list)
    for filing in filings:
        if filing.form == "8-K":
            eligible = eligible_session(filing, sessions)
            if eligible is not None and start <= eligible <= end:
                events[eligible].append(filing)

    audit = {"candidate_sessions": len(events), "missing_item_sessions": 0,
             "incomplete_market_sessions": 0, "usable_sessions": 0,
             "missing_acceptance_filings": 0}
    rows = []
    for index, session in enumerate(sessions):
        if session not in events:
            continue
        event_filings = sorted(events[session], key=lambda filing: filing.accession)
        audit["missing_acceptance_filings"] += sum(
            filing.acceptance_datetime is None for filing in event_filings
        )
        # A partially classified multi-filing event would make item indicators ambiguous.
        if any(not filing.items for filing in event_filings):
            audit["missing_item_sessions"] += 1
            continue
        if index < 60 or index + 5 >= len(sessions):
            audit["incomplete_market_sessions"] += 1
            continue
        window = sessions[index - 60:index + 6]
        if any(day not in prices for day in window):
            audit["incomplete_market_sessions"] += 1
            continue
        closes = np.asarray([prices[day].adj_close for day in window], dtype=float)
        volumes = np.asarray([prices[day].volume for day in window[41:61]], dtype=float)
        if not np.all(np.isfinite(closes)) or np.any(closes <= 0):
            audit["incomplete_market_sessions"] += 1
            continue
        trailing = np.diff(np.log(closes[:61]))
        future = np.diff(np.log(closes[60:]))
        volume_std = float(volumes.std())
        items = {item for filing in event_filings for item in filing.items or ()}
        other = bool(items - set(ITEM_CODES) - {"9.01"})
        latest_acceptance = max((filing.acceptance_datetime for filing in event_filings
                                 if filing.acceptance_datetime), default=None)
        rows.append(EventRow(
            ticker=ticker, sector=sector, session=session.isoformat(),
            target_end_session=sessions[index + 5].isoformat(),
            cutoff_at=datetime.combine(session, time(17), tzinfo=NEW_YORK).isoformat(),
            realized_vol_5d=float(np.sqrt(np.mean(future ** 2))),
            market_return_1d=float(trailing[-1]),
            market_return_5d=float(trailing[-5:].sum()),
            market_return_20d=float(trailing[-20:].sum()),
            market_vol_5d=float(np.sqrt(np.mean(trailing[-5:] ** 2))),
            market_vol_20d=float(np.sqrt(np.mean(trailing[-20:] ** 2))),
            market_vol_60d=float(np.sqrt(np.mean(trailing ** 2))),
            market_volume_z_20d=float((volumes[-1] - volumes.mean()) / volume_std)
            if volume_std else 0.0,
            filing_count=len(event_filings),
            item_202=int("2.02" in items), item_101=int("1.01" in items),
            item_502=int("5.02" in items), item_701=int("7.01" in items),
            item_801=int("8.01" in items), item_other=int(other),
            accessions=json.dumps([filing.accession for filing in event_filings]),
            filing_items=json.dumps(sorted(items)),
            latest_acceptance_datetime=latest_acceptance,
            latest_retrieved_at=max(filing.retrieved_at for filing in event_filings),
        ))
    audit["usable_sessions"] = len(rows)
    return rows, audit


def event_frame(rows: list[EventRow]) -> pd.DataFrame:
    return pd.DataFrame([asdict(row) for row in rows])
