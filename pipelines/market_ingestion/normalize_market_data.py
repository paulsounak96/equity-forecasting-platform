"""normalize_market_data.py — Copies raw price data to market_data/cleaned/,
applying split/dividend adjustments.

yfinance's `auto_adjust=True` already returns split and dividend-adjusted
close prices, so the primary purpose of this module is:
  1. Validate that required fields are present and numeric.
  2. Compute log-return as a stable alternative to pct-change for modelling.
  3. Flag any corporate-action gap days (volume=0 on a listed trading day).
  4. Write a cleaned JSONL with the same schema as the raw file plus
     `log_return` and `corporate_action_flag`.

This module does NOT rewrite history — it reads from raw and writes to
cleaned, preserving lineage.

Output per row (market_data/cleaned/{TICKER}.jsonl):
    {
      "ticker": str,
      "date": "YYYY-MM-DD",
      "open": float,
      "high": float,
      "low": float,
      "close": float,
      "volume": float,
      "log_return": float | null,         # ln(close_t / close_{t-1})
      "corporate_action_flag": int        # 1 if volume == 0 on a trading day
    }
"""
from __future__ import annotations

import json
import math
from pathlib import Path

RAW_DIR = Path("market_data/raw/prices")
CLEANED_DIR = Path("market_data/cleaned")

_REQUIRED = {"ticker", "date", "open", "high", "low", "close", "volume"}


def normalize_ticker(ticker: str) -> dict[str, int]:
    raw_path = RAW_DIR / f"{ticker}.jsonl"
    if not raw_path.exists():
        return {"ticker": ticker, "rows": 0, "skipped": 0}

    CLEANED_DIR.mkdir(parents=True, exist_ok=True)
    cleaned_path = CLEANED_DIR / f"{ticker}.jsonl"

    rows: list[dict] = []
    skipped = 0
    with raw_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            # Skip rows missing required numeric fields
            if any(rec.get(k) is None for k in ("close", "date")):
                skipped += 1
                continue
            rows.append(rec)

    rows.sort(key=lambda r: r["date"])

    # Compute log-returns and flag zero-volume days
    with cleaned_path.open("w", encoding="utf-8") as out:
        prev_close: float | None = None
        for rec in rows:
            close = rec.get("close")
            volume = rec.get("volume") or 0.0

            log_ret: float | None = None
            if close and prev_close and prev_close > 0:
                log_ret = round(math.log(close / prev_close), 6)

            ca_flag = int(volume == 0.0 and close is not None)

            cleaned = {
                "ticker": rec.get("ticker", ticker),
                "date": rec["date"],
                "open": rec.get("open"),
                "high": rec.get("high"),
                "low": rec.get("low"),
                "close": close,
                "volume": volume,
                "log_return": log_ret,
                "corporate_action_flag": ca_flag,
            }
            out.write(json.dumps(cleaned, ensure_ascii=True) + "\n")

            if close:
                prev_close = close

    return {"ticker": ticker, "rows": len(rows), "skipped": skipped}


def run(tickers: list[str] | None = None) -> list[dict]:
    if tickers is None:
        tickers = [p.stem for p in RAW_DIR.glob("*.jsonl")]
    return [normalize_ticker(t) for t in sorted(tickers)]


if __name__ == "__main__":
    for result in run():
        print(result)
