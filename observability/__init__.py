"""Observability layer — logging, metrics, run tracking.

Section 26:
Track:
- Coverage distributions
- Degraded mode frequency
- Model latency
- Feature completeness

Persist run artifacts.
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class RunMetrics:
    """Metrics for one pipeline run."""
    run_id: str
    ticker: str
    timestamp: str
    duration_seconds: float = 0.0
    # Coverage
    market_coverage: float = 0.0
    text_coverage: float = 0.0
    vision_coverage: float = 0.0
    product_coverage: float = 0.0
    overall_coverage: float = 0.0
    # Mode
    degraded_mode: bool = False
    degraded_reasons: list[str] = field(default_factory=list)
    # Feature completeness
    features_total: int = 0
    features_populated: int = 0
    features_missing: int = 0
    # Prediction
    baseline_direction: str = ""
    augmented_direction: str = ""
    prediction_delta: float | None = None
    # Errors
    errors: list[str] = field(default_factory=list)


@dataclass
class LatencyBreakdown:
    """Latency for each pipeline stage."""
    market_ingestion_ms: float = 0.0
    text_ingestion_ms: float = 0.0
    vision_ingestion_ms: float = 0.0
    product_ingestion_ms: float = 0.0
    feature_computation_ms: float = 0.0
    model_training_ms: float = 0.0
    model_prediction_ms: float = 0.0
    total_ms: float = 0.0


class RunTracker:
    """Track a single pipeline run from start to finish."""

    def __init__(self, run_id: str, ticker: str):
        self.run_id = run_id
        self.ticker = ticker
        self.start_time = time.monotonic()
        self.timestamp = datetime.now(timezone.utc).isoformat()
        self.metrics = RunMetrics(
            run_id=run_id,
            ticker=ticker,
            timestamp=self.timestamp,
        )
        self.latency = LatencyBreakdown()
        self._stage_start: float | None = None

    def start_stage(self) -> None:
        """Mark the start of a pipeline stage."""
        self._stage_start = time.monotonic()

    def end_stage(self, stage: str) -> float:
        """Mark end of stage. Returns elapsed ms."""
        if self._stage_start is None:
            return 0.0
        elapsed_ms = (time.monotonic() - self._stage_start) * 1000
        setattr(self.latency, f"{stage}_ms", elapsed_ms)
        self._stage_start = None
        return elapsed_ms

    def record_coverage(
        self,
        market: float = 0.0,
        text: float = 0.0,
        vision: float = 0.0,
        product: float = 0.0,
    ) -> None:
        self.metrics.market_coverage = market
        self.metrics.text_coverage = text
        self.metrics.vision_coverage = vision
        self.metrics.product_coverage = product
        self.metrics.overall_coverage = (market * 0.4 + text * 0.25 + vision * 0.1 + product * 0.25)

    def record_features(self, total: int, populated: int) -> None:
        self.metrics.features_total = total
        self.metrics.features_populated = populated
        self.metrics.features_missing = total - populated

    def record_prediction(
        self,
        baseline_dir: str,
        augmented_dir: str = "",
        delta: float | None = None,
    ) -> None:
        self.metrics.baseline_direction = baseline_dir
        self.metrics.augmented_direction = augmented_dir
        self.metrics.prediction_delta = delta

    def mark_degraded(self, reasons: list[str]) -> None:
        self.metrics.degraded_mode = True
        self.metrics.degraded_reasons = reasons

    def add_error(self, error: str) -> None:
        self.metrics.errors.append(error)

    def finalize(self) -> RunMetrics:
        """Finalize the run and compute total duration."""
        self.metrics.duration_seconds = time.monotonic() - self.start_time
        self.latency.total_ms = self.metrics.duration_seconds * 1000
        return self.metrics

    def save(self, output_dir: Path | None = None) -> Path:
        """Persist run metrics to data/runs/."""
        if output_dir is None:
            output_dir = Path("data/runs")
        output_dir.mkdir(parents=True, exist_ok=True)

        filename = f"{self.run_id}_{self.ticker}_{self.timestamp[:10]}.json"
        filepath = output_dir / filename

        payload = {
            "metrics": asdict(self.metrics),
            "latency": asdict(self.latency),
        }
        filepath.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        logger.info(f"Run metrics saved: {filepath}")
        return filepath


def load_run_history(runs_dir: Path | None = None, limit: int = 50) -> list[RunMetrics]:
    """Load recent run metrics for observability dashboard."""
    if runs_dir is None:
        runs_dir = Path("data/runs")
    if not runs_dir.exists():
        return []

    runs = []
    for path in sorted(runs_dir.glob("*.json"), reverse=True)[:limit]:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            metrics_data = data.get("metrics", data)
            runs.append(RunMetrics(**{k: v for k, v in metrics_data.items()
                                     if k in RunMetrics.__dataclass_fields__}))
        except (json.JSONDecodeError, TypeError):
            continue
    return runs


def compute_degraded_mode_frequency(runs: list[RunMetrics]) -> float:
    """Fraction of recent runs that entered degraded mode."""
    if not runs:
        return 0.0
    return sum(1 for r in runs if r.degraded_mode) / len(runs)


def compute_average_latency(runs: list[RunMetrics]) -> float:
    """Average duration in seconds across recent runs."""
    if not runs:
        return 0.0
    return sum(r.duration_seconds for r in runs) / len(runs)
