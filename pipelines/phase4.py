"""Run the fixed SEC 8-K item and five-session volatility experiment."""
from __future__ import annotations

import argparse
import json
from datetime import date, datetime, time, timedelta, timezone
from importlib.metadata import version
from pathlib import Path

from ingestion.filings.history import fetch_submission_history, fetch_ticker_cik_map
from ingestion.market import fetch_market_data
from models.evaluation.event_volatility import evaluate_event_volatility
from pipelines.event_volatility import build_event_panel, event_frame
from pipelines.historical_panel import NEW_YORK, nyse_schedule


# Fixed before inspecting the target. These current firms do not recreate a
# historical index membership list.
COHORT = {
    "Information technology": ("AAPL", "MSFT", "NVDA", "CSCO"),
    "Consumer discretionary": ("AMZN", "HD", "MCD", "NKE"),
    "Health care": ("JNJ", "PFE", "UNH", "ABBV"),
    "Financials": ("JPM", "BAC", "GS", "BLK"),
    "Energy": ("XOM", "CVX", "COP", "SLB"),
    "Industrials": ("CAT", "DE", "UPS", "HON"),
}
ORIGIN_START = date(2018, 1, 1)
ORIGIN_END = date(2026, 12, 22)


def final_target_cutoff(origin_end: date) -> datetime:
    """The last five-session label can be read after its fifth market close."""
    future = nyse_schedule(origin_end + timedelta(days=1), origin_end + timedelta(days=20))
    if len(future) < 5:
        raise ValueError("Exchange calendar does not cover the final target window")
    last_target_day = future.index[4].date()
    return datetime.combine(last_target_day, time(17), tzinfo=NEW_YORK)


def run_phase4(output_dir: Path = Path("data/phase4")) -> dict:
    if datetime.now(NEW_YORK) < final_target_cutoff(ORIGIN_END):
        raise ValueError("The fixed five-session target window is not yet complete")
    output_dir.mkdir(parents=True, exist_ok=True)
    warmup = ORIGIN_START - timedelta(days=120)
    schedule = nyse_schedule(warmup, ORIGIN_END + timedelta(days=15))
    lookback_days = (datetime.now(timezone.utc).date() - warmup).days + 2
    cik_map, mapping_retrieved_at = fetch_ticker_cik_map()

    rows = []
    audit = {}
    for sector, tickers in COHORT.items():
        for ticker in tickers:
            cik = cik_map.get(ticker)
            info = {"sector": sector, "cik": cik, "market_error": None,
                    "filing_error": None, "candidate_sessions": 0,
                    "missing_item_sessions": 0, "incomplete_market_sessions": 0,
                    "usable_sessions": 0, "missing_acceptance_filings": 0}
            if cik is None:
                info["filing_error"] = "ticker_missing_from_sec_mapping"
                audit[ticker] = info
                continue
            market, market_result = fetch_market_data(ticker, lookback_days=lookback_days)
            info["market_error"] = market_result.error
            info["market_source"] = market_result.source
            info["market_sessions"] = len(market)
            info["market_cache_age_seconds"] = market_result.staleness_seconds
            try:
                filings = fetch_submission_history(ticker, warmup, ORIGIN_END, cik=cik)
                info["eight_k_filings"] = sum(f.form == "8-K" for f in filings)
                info["filing_source_files"] = sorted({f.source_file for f in filings})
                info["filings_retrieved_at"] = sorted({f.retrieved_at for f in filings})
            except (RuntimeError, ValueError, OSError) as exc:
                info["filing_error"] = str(exc)
                audit[ticker] = info
                if "SEC access denied" in str(exc):
                    raise  # Respect a source denial; do not continue the batch.
                continue
            if market_result.success:
                ticker_rows, counts = build_event_panel(
                    ticker, sector, market, filings, schedule, ORIGIN_START, ORIGIN_END,
                )
                rows.extend(ticker_rows)
                info.update(counts)
            audit[ticker] = info

    panel = event_frame(rows)
    candidate = sum(info["candidate_sessions"] for info in audit.values())
    missing_items = sum(info["missing_item_sessions"] for info in audit.values())
    covered = (candidate - missing_items) / candidate if candidate else 0.0
    issuers = sum(info["usable_sessions"] > 0 for info in audit.values())
    sectors = len({info["sector"] for info in audit.values() if info["usable_sessions"] > 0})
    pre2025 = sum(row.session < "2025-01-01" for row in rows)
    heldout = sum(row.session >= "2025-01-01" for row in rows)
    passed = (issuers >= 18 and sectors >= 5 and pre2025 >= 500
              and heldout >= 150 and covered >= 0.9)
    gate = {"passed": passed, "issuers": issuers, "sectors": sectors,
            "pre2025_events": pre2025, "heldout_events": heldout,
            "candidate_event_sessions": candidate, "missing_item_sessions": missing_items,
            "item_coverage": covered,
            "requirements": {"issuers": 18, "sectors": 5, "pre2025_events": 500,
                             "heldout_events": 150, "item_coverage": 0.9}}
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "protocol": "fixed_8k_event_five_session_volatility_v1",
        "origin_period": {"start": ORIGIN_START.isoformat(), "end": ORIGIN_END.isoformat()},
        "ticker_mapping_retrieved_at": mapping_retrieved_at,
        "versions": {"yfinance": version("yfinance"),
                     "scikit_learn": version("scikit-learn"),
                     "pandas_market_calendars": version("pandas-market-calendars")},
        "cohort": {sector: list(tickers) for sector, tickers in COHORT.items()},
        "audit": audit, "gate": gate, "evaluation": None,
    }
    if passed:
        evaluation, predictions = evaluate_event_volatility(panel)
        report["evaluation"] = evaluation
        panel.to_csv(output_dir / "panel.csv", index=False)
        predictions.to_csv(output_dir / "holdout_predictions.csv", index=False)
    (output_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/phase4"))
    args = parser.parse_args()
    report = run_phase4(args.output_dir)
    print(json.dumps({"gate": report["gate"], "evaluation": report["evaluation"]}, indent=2))
    print(f"Report: {args.output_dir / 'report.json'}")


if __name__ == "__main__":
    main()
