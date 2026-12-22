"""Assemble market and SEC metadata on an exchange-session clock."""
from __future__ import annotations

from bisect import bisect_right
import json
from dataclasses import asdict, dataclass
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal

from ingestion.filings.history import Submission
from ingestion.market import MarketSnapshot


NEW_YORK = ZoneInfo("America/New_York")


@dataclass(frozen=True)
class PanelRow:
    ticker: str
    session: str
    target_session: str
    cutoff_at: str
    target_up: int
    market_return_1d: float
    market_return_5d: float
    market_return_20d: float
    market_volatility_20d: float
    market_volume_z_20d: float
    sec_10k_30d: int
    sec_10q_30d: int
    sec_8k_30d: int
    sec_days_since_last: int | None
    sec_event_session: int
    sec_no_prior_filing: int
    sec_missing_acceptance_30d: int
    sec_accessions_30d: str
    sec_latest_acceptance_datetime: str | None
    sec_latest_retrieved_at: str | None


def nyse_schedule(start: date, end: date) -> pd.DataFrame:
    """Return NYSE sessions and UTC market closes, including early closes."""
    return mcal.get_calendar("NYSE").schedule(start_date=start, end_date=end)


def eligible_session(filing: Submission, sessions: list[date]) -> date | None:
    """Wait until the first complete session after the filing/acceptance date."""
    earliest = date.fromisoformat(filing.filing_date)
    if filing.acceptance_datetime:
        try:
            accepted_date = date.fromisoformat(filing.acceptance_datetime[:10])
            earliest = max(earliest, accepted_date)
        except ValueError:
            raise ValueError(f"Invalid acceptance date for {filing.accession}") from None
    pos = bisect_right(sessions, earliest)
    return sessions[pos] if pos < len(sessions) else None


def build_panel(ticker: str, market: list[MarketSnapshot], filings: list[Submission],
                schedule: pd.DataFrame) -> list[PanelRow]:
    """Use only adjacent scheduled sessions with complete price history."""
    sessions = [stamp.date() for stamp in schedule.index]
    if sessions != sorted(set(sessions)):
        raise ValueError("Exchange schedule must contain unique ordered sessions")
    if any(row.ticker.upper() != ticker.upper() for row in market):
        raise ValueError("Market ticker mismatch")
    if any(row.ticker.upper() != ticker.upper() for row in filings):
        raise ValueError("Filing ticker mismatch")
    prices = {date.fromisoformat(row.date): row for row in market}
    if len(prices) != len(market):
        raise ValueError("Duplicate market session")

    available: list[tuple[date, Submission]] = []
    for filing in filings:
        session = eligible_session(filing, sessions)
        if session is not None:
            available.append((session, filing))
    available.sort(key=lambda item: (item[0], item[1].accession))

    rows = []
    for i in range(20, len(sessions) - 1):
        window = sessions[i - 20:i + 2]
        if any(day not in prices for day in window):
            continue
        day = sessions[i]
        cutoff = datetime.combine(day, time(17), tzinfo=NEW_YORK)
        market_close = schedule.iloc[i]["market_close"].to_pydatetime()
        if market_close > cutoff:
            raise ValueError(f"Exchange close follows research cutoff on {day}")
        closes = np.array([prices[d].adj_close for d in window], dtype=float)
        volumes = np.array([prices[d].volume for d in window[1:-1]], dtype=float)
        if not np.all(np.isfinite(closes)) or np.any(closes <= 0):
            raise ValueError(f"Invalid adjusted close near {day}")
        returns = np.diff(np.log(closes[:-1]))
        std = float(np.std(volumes))
        recent_filings = [(eligible, filing) for eligible, filing in available
                          if day - timedelta(days=30) < eligible <= day]
        prior = [(eligible, filing) for eligible, filing in available if eligible <= day]
        latest = prior[-1][1] if prior else None
        rows.append(PanelRow(
            ticker=ticker.upper(), session=day.isoformat(),
            target_session=sessions[i + 1].isoformat(), cutoff_at=cutoff.isoformat(),
            target_up=int(closes[-1] > closes[-2]),
            market_return_1d=float(returns[-1]),
            market_return_5d=float(np.log(closes[-2] / closes[-7])),
            market_return_20d=float(np.log(closes[-2] / closes[-22])),
            market_volatility_20d=float(np.std(returns)),
            market_volume_z_20d=float((volumes[-1] - volumes.mean()) / std) if std else 0.0,
            sec_10k_30d=sum(f.form == "10-K" for _, f in recent_filings),
            sec_10q_30d=sum(f.form == "10-Q" for _, f in recent_filings),
            sec_8k_30d=sum(f.form == "8-K" for _, f in recent_filings),
            sec_days_since_last=(day - prior[-1][0]).days if prior else None,
            sec_event_session=int(any(eligible == day for eligible, _ in available)),
            sec_no_prior_filing=int(not prior),
            sec_missing_acceptance_30d=sum(not f.acceptance_datetime for _, f in recent_filings),
            sec_accessions_30d=json.dumps([f.accession for _, f in recent_filings]),
            sec_latest_acceptance_datetime=latest.acceptance_datetime if latest else None,
            sec_latest_retrieved_at=latest.retrieved_at if latest else None,
        ))
    return rows


def panel_frame(rows: list[PanelRow]) -> pd.DataFrame:
    return pd.DataFrame([asdict(row) for row in rows])
