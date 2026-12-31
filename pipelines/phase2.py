"""Run the predeclared five-ticker SEC coverage audit and paired experiment."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from importlib.metadata import version
from pathlib import Path

from ingestion.filings.history import fetch_submission_history
from ingestion.market import fetch_market_data
from models.evaluation.paired_backtest import paired_backtest
from pipelines.historical_panel import NEW_YORK, build_panel, nyse_schedule, panel_frame


PILOT = ("AAPL", "MSFT", "AMZN", "TSLA", "LOGI")
MIN_ROWS_PER_TICKER = 756  # About three trading years.
MIN_EVENT_SESSIONS = 100


def run_phase2(start: date, end: date, output_dir: Path = Path("data/phase2")) -> dict:
    if end <= start:
        raise ValueError("end must follow start")
    today = datetime.now(NEW_YORK).date()
    if end > today:
        raise ValueError("end cannot be in the future")
    output_dir.mkdir(parents=True, exist_ok=True)
    warmup_start = start - timedelta(days=90)
    schedule = nyse_schedule(warmup_start, end)
    lookback_days = (today - warmup_start).days + 2

    all_rows = []
    audit = {}
    for ticker in PILOT:
        market, market_result = fetch_market_data(ticker, lookback_days=lookback_days)
        info = {
            "market_sessions": sum(start.isoformat() <= row.date <= end.isoformat() for row in market),
            "market_error": market_result.error,
            "market_source": market_result.source,
            "market_cache_age_seconds": market_result.staleness_seconds,
            "filing_error": None,
            "filings_by_form": {},
            "missing_acceptance_timestamps": None,
            "panel_rows": 0,
            "event_sessions": 0,
        }
        try:
            filings = fetch_submission_history(ticker, warmup_start, end)
        except (RuntimeError, ValueError, OSError) as exc:
            info["filing_error"] = str(exc)
            audit[ticker] = info
            if "SEC access denied" in str(exc):
                raise
            continue
        period_filings = [f for f in filings if start.isoformat() <= f.filing_date <= end.isoformat()]
        info["filings_by_form"] = dict(Counter(f.form for f in period_filings))
        info["missing_acceptance_timestamps"] = sum(not f.acceptance_datetime for f in period_filings)
        info["filing_source_files"] = sorted({f.source_file for f in filings})
        info["filings_retrieved_at"] = sorted({f.retrieved_at for f in filings})
        if market_result.success:
            rows = [row for row in build_panel(ticker, market, filings, schedule)
                    if start.isoformat() <= row.session <= end.isoformat()]
            info["panel_rows"] = len(rows)
            info["event_sessions"] = sum(row.sec_event_session for row in rows)
            if rows:
                info["first_panel_session"] = rows[0].session
                info["last_panel_session"] = rows[-1].session
            all_rows.extend(rows)
        audit[ticker] = info

    included = [ticker for ticker in PILOT if audit[ticker]["panel_rows"] >= MIN_ROWS_PER_TICKER]
    event_sessions = sum(audit[ticker]["event_sessions"] for ticker in included)
    gate_passed = len(included) >= 3 and event_sessions >= MIN_EVENT_SESSIONS
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "protocol_version": 1,
        "dependencies": {
            "pandas_market_calendars": version("pandas-market-calendars"),
            "scikit_learn": version("scikit-learn"),
            "yfinance": version("yfinance"),
        },
        "calendar": "NYSE via pandas_market_calendars",
        "period": {"start": start.isoformat(), "end": end.isoformat()},
        "pilot": list(PILOT), "audit": audit,
        "gate": {
            "passed": gate_passed, "included_tickers": included,
            "excluded_tickers": [ticker for ticker in PILOT if ticker not in included],
            "minimum_rows_per_ticker": MIN_ROWS_PER_TICKER,
            "minimum_pooled_event_sessions": MIN_EVENT_SESSIONS,
            "observed_pooled_event_sessions": event_sessions,
            "reason": None if gate_passed else "coverage_gate_not_met",
        },
        "backtest": None,
    }
    if gate_passed:
        frame = panel_frame([row for row in all_rows if row.ticker in included])
        frame.to_csv(output_dir / "panel.csv", index=False)
        report["backtest"] = paired_backtest(frame)
    else:
        (output_dir / "panel.csv").unlink(missing_ok=True)

    (output_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/phase2"))
    parser.add_argument("--start", type=date.fromisoformat, help="First research session (YYYY-MM-DD)")
    parser.add_argument("--end", type=date.fromisoformat, help="Last research session (YYYY-MM-DD)")
    args = parser.parse_args()
    end = args.end or datetime.now(NEW_YORK).date()
    start = args.start or end - timedelta(days=365 * 5 + 2)
    report = run_phase2(start, end, args.output_dir)
    print(json.dumps({"audit": report["audit"], "gate": report["gate"],
                      "backtest_splits": report["backtest"]["split_count"] if report["backtest"] else 0},
                     indent=2))
    print(f"Report: {args.output_dir / 'report.json'}")


if __name__ == "__main__":
    main()
