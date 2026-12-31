from dataclasses import replace
from datetime import date

import numpy as np

from ingestion.filings.history import Submission, parse_submissions
from ingestion.market import MarketSnapshot
from pipelines.event_volatility import build_event_panel
from pipelines.historical_panel import nyse_schedule
from pipelines.phase4 import final_target_cutoff


def _filing(accession: str, accepted: str, items: tuple[str, ...] | None) -> Submission:
    return Submission(
        ticker="AAPL", cik="0000320193", accession=accession, form="8-K",
        filing_date=accepted[:10], acceptance_datetime=accepted,
        report_date=None, primary_document="filing.htm", source_file="fixture",
        retrieved_at="2026-12-31T00:00:00+00:00", items=items,
    )


def test_sec_items_are_parsed_without_inventing_missing_codes():
    payload = {"filings": {"recent": {
        "accessionNumber": ["0000320193-24-000001", "0000320193-24-000002"],
        "form": ["8-K", "8-K"], "filingDate": ["2024-11-29", "2024-12-03"],
        "items": ["2.02,9.01", ""],
    }}}
    records = parse_submissions(payload, "AAPL", "0000320193", "fixture",
                                "2026-12-31T00:00:00+00:00",
                                date(2024, 1, 1), date(2024, 12, 31))
    assert records[0].items == ("2.02", "9.01")
    assert records[1].items is None


def test_final_target_cutoff_uses_exchange_sessions_across_christmas():
    cutoff = final_target_cutoff(date(2026, 12, 22))
    assert cutoff.isoformat() == "2026-12-30T17:00:00-05:00"


def test_event_rows_lag_filing_and_keep_future_prices_out_of_features():
    schedule = nyse_schedule(date(2024, 8, 1), date(2024, 12, 31))
    sessions = [stamp.date() for stamp in schedule.index]
    prices = [MarketSnapshot(
        ticker="AAPL", date=day.isoformat(), open=100 + i, high=101 + i,
        low=99 + i, close=100 + i, adj_close=100 + i, volume=1000 + i,
    ) for i, day in enumerate(sessions)]
    filings = [
        _filing("0000320193-24-000001", "2024-11-29T14:00:00", ("2.02", "9.01")),
        _filing("0000320193-24-000002", "2024-11-29T15:00:00", ("5.02",)),
        _filing("0000320193-24-000003", "2024-12-03T16:00:00", None),
    ]
    rows, audit = build_event_panel("AAPL", "Technology", prices, filings, schedule,
                                    date(2024, 10, 1), date(2024, 12, 20))
    assert audit["candidate_sessions"] == 2
    assert audit["missing_item_sessions"] == 1
    assert len(rows) == 1
    row = rows[0]
    assert row.session == "2024-12-02"  # First full session after Black Friday.
    assert row.target_end_session == "2024-12-09"
    assert row.filing_count == 2
    assert row.item_202 == row.item_502 == 1
    assert row.item_other == 0  # 9.01 is an exhibits label.

    changed = prices.copy()
    future_index = sessions.index(date(2024, 12, 3))
    changed[future_index] = replace(changed[future_index], adj_close=250)
    changed_rows, _ = build_event_panel("AAPL", "Technology", changed, filings, schedule,
                                        date(2024, 10, 1), date(2024, 12, 20))
    assert changed_rows[0].market_vol_20d == row.market_vol_20d
    assert changed_rows[0].market_return_1d == row.market_return_1d
    assert changed_rows[0].realized_vol_5d != row.realized_vol_5d
