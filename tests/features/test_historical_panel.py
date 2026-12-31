from datetime import date

from ingestion.filings.history import Submission
from ingestion.market import MarketSnapshot
from pipelines.historical_panel import build_panel, nyse_schedule


def test_filing_waits_until_next_full_session_after_early_close():
    schedule = nyse_schedule(date(2026, 10, 1), date(2026, 12, 4))
    market = [MarketSnapshot("AAPL", stamp.date().isoformat(), 100 + i, 101 + i,
                             99 + i, 100 + i, 100 + i, 1000 + i)
              for i, stamp in enumerate(schedule.index)]
    filing = Submission("AAPL", "0000320193", "0000320193-26-000001", "8-K",
                        "2026-11-27", "2026-11-27T12:00:00.000Z", None,
                        None, "CIK0000320193.json", "2026-12-01T00:00:00+00:00")
    rows = build_panel("AAPL", market, [filing], schedule)
    by_day = {row.session: row for row in rows}

    assert by_day["2026-11-27"].sec_event_session == 0
    assert by_day["2026-11-30"].sec_event_session == 1
    assert by_day["2026-11-30"].sec_8k_30d == 1
    assert by_day["2026-11-27"].cutoff_at.endswith("-05:00")
    assert by_day["2026-11-27"].target_session == "2026-11-30"


def test_missing_market_session_does_not_bridge_target():
    schedule = nyse_schedule(date(2026, 10, 1), date(2026, 12, 4))
    market = [MarketSnapshot("AAPL", stamp.date().isoformat(), 100, 101, 99, 100, 100, 1000)
              for stamp in schedule.index if stamp.date().isoformat() != "2026-11-30"]
    rows = build_panel("AAPL", market, [], schedule)
    assert "2026-11-27" not in {row.session for row in rows}


def test_acceptance_date_after_filing_date_delays_eligibility():
    schedule = nyse_schedule(date(2026, 10, 1), date(2026, 12, 4))
    market = [MarketSnapshot("AAPL", stamp.date().isoformat(), 100, 101, 99, 100, 100, 1000)
              for stamp in schedule.index]
    filing = Submission("AAPL", "0000320193", "0000320193-26-000001", "8-K",
                        "2026-11-27", "2026-11-30T18:00:00.000Z", None,
                        None, "CIK0000320193.json", "2026-12-01T00:00:00+00:00")
    by_day = {row.session: row for row in build_panel("AAPL", market, [filing], schedule)}
    assert by_day["2026-11-30"].sec_event_session == 0
    assert by_day["2026-12-01"].sec_event_session == 1
