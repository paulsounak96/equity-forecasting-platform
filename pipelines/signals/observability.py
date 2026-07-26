"""observability.py — Run-level artifact persistence for reproducibility and monitoring.

Persists per Section 20 of plan_new.md:
  - run_manifest.json: run_id, timestamps, config, and source budgets
  - coverage_report.json: denominator details for each signal
  - feature_snapshot.json: model input for reproducibility
  - prediction_report.json: baseline vs augmented outputs
"""
from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path


OUTPUT_DIR = Path("data/runs")


def save_run_manifest(
    run_id: str,
    ticker: str,
    config: dict,
    start_time: datetime,
    end_time: datetime,
    scrape_budget: int,
    scrape_succeeded: int,
    output_dir: Path = OUTPUT_DIR,
) -> Path:
    """Save run manifest with metadata."""
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "run_id": run_id,
        "ticker": ticker,
        "start_time_utc": start_time.isoformat(),
        "end_time_utc": end_time.isoformat(),
        "duration_seconds": (end_time - start_time).total_seconds(),
        "config": config,
        "scrape_budget": scrape_budget,
        "scrape_succeeded": scrape_succeeded,
        "scrape_coverage_rate": scrape_succeeded / scrape_budget if scrape_budget > 0 else 0.0,
    }
    path = output_dir / f"run_manifest_{run_id}.json"
    path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    return path


def save_coverage_report(
    run_id: str,
    ticker: str,
    signal_vector: object,
    output_dir: Path = OUTPUT_DIR,
) -> Path:
    """Save coverage report with denominator details."""
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "run_id": run_id,
        "ticker": ticker,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "signal_vector": asdict(signal_vector) if hasattr(signal_vector, "__dataclass_fields__") else {},
    }
    path = output_dir / f"coverage_report_{run_id}.json"
    path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return path


def save_feature_snapshot(
    run_id: str,
    ticker: str,
    feature_row: dict,
    market_features: dict,
    output_dir: Path = OUTPUT_DIR,
) -> Path:
    """Save feature snapshot for model reproducibility."""
    output_dir.mkdir(parents=True, exist_ok=True)
    snapshot = {
        "run_id": run_id,
        "ticker": ticker,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "signal_features": feature_row,
        "market_features": market_features,
    }
    path = output_dir / f"feature_snapshot_{run_id}.json"
    path.write_text(json.dumps(snapshot, indent=2, default=str), encoding="utf-8")
    return path


def save_prediction_report(
    run_id: str,
    ticker: str,
    prediction: dict,
    benchmark: dict | None = None,
    output_dir: Path = OUTPUT_DIR,
) -> Path:
    """Save prediction report with baseline vs augmented outputs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "run_id": run_id,
        "ticker": ticker,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "prediction": prediction,
        "benchmark": benchmark,
    }
    path = output_dir / f"prediction_report_{run_id}.json"
    path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return path
