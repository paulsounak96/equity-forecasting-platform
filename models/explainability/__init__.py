"""Explainability — feature contributions, baseline vs augmented deltas, confidence.

Section 19:
For every prediction:
- Top contributing features
- Baseline vs augmented delta
- Confidence conditioning on coverage

Explainability must degrade gracefully.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class FeatureContribution:
    """One feature's contribution to the prediction."""
    feature_name: str
    value: float | None
    contribution: float  # Signed magnitude
    direction: str  # "bullish" or "bearish"
    source: str  # "market", "text", "vision", "product"


@dataclass
class PredictionExplanation:
    """Full explanation for one prediction."""
    ticker: str
    effective_date: str
    # Predictions
    baseline_direction: str
    baseline_probability_up: float
    augmented_direction: str | None
    augmented_probability_up: float | None
    # Delta
    prediction_delta: float | None  # augmented_p - baseline_p
    delta_interpretation: str  # human-readable explanation
    # Feature contributions (sorted by |contribution|)
    top_contributors: list[FeatureContribution] = field(default_factory=list)
    # Confidence
    confidence_score: float = 0.0
    coverage_condition: str = ""  # "full", "partial", "minimal"
    # Degraded mode
    degraded: bool = False
    degraded_reason: str = ""


def explain_prediction(
    ticker: str,
    effective_date: str,
    baseline_prob: float,
    augmented_prob: float | None,
    feature_values: dict,
    feature_weights: np.ndarray | None = None,
    feature_names: list[str] | None = None,
    coverage_score: float = 1.0,
) -> PredictionExplanation:
    """Generate explanation for a prediction.

    Computes feature contributions using weight * value heuristic.
    """
    baseline_dir = "up" if baseline_prob >= 0.5 else "down"
    augmented_dir = None
    delta = None
    delta_interp = "No alternative data available for comparison."

    if augmented_prob is not None:
        augmented_dir = "up" if augmented_prob >= 0.5 else "down"
        delta = augmented_prob - baseline_prob

        if abs(delta) < 0.02:
            delta_interp = "Alternative data has minimal impact on the forecast (delta < 2%)."
        elif delta > 0:
            delta_interp = (
                f"Alternative data shifts the forecast {delta:+.1%} toward bullish. "
                "This suggests demand/sentiment signals are more optimistic than pure market technicals."
            )
        else:
            delta_interp = (
                f"Alternative data shifts the forecast {delta:+.1%} toward bearish. "
                "This suggests demand/sentiment signals are more pessimistic than pure market technicals."
            )

    # Feature contributions
    contributors = []
    if feature_weights is not None and feature_names is not None:
        # Use weight * centered value as contribution proxy
        for i, name in enumerate(feature_names):
            if i >= len(feature_weights):
                break
            val = feature_values.get(name)
            if val is None:
                continue
            # Contribution = weight * (value - 0) since we z-normalize
            contrib = float(feature_weights[i] * val)
            source = _infer_source(name)
            contributors.append(FeatureContribution(
                feature_name=name,
                value=val,
                contribution=contrib,
                direction="bullish" if contrib > 0 else "bearish",
                source=source,
            ))
    else:
        # Fallback: use deviation from neutral as proxy
        for name, val in feature_values.items():
            if val is None:
                continue
            # Heuristic: deviation from 0 is the "contribution"
            contrib = float(val) if isinstance(val, (int, float)) else 0.0
            source = _infer_source(name)
            contributors.append(FeatureContribution(
                feature_name=name,
                value=val,
                contribution=contrib,
                direction="bullish" if contrib > 0 else "bearish",
                source=source,
            ))

    # Sort by absolute contribution
    contributors.sort(key=lambda c: abs(c.contribution), reverse=True)

    # Coverage condition
    if coverage_score >= 0.7:
        coverage_cond = "full"
    elif coverage_score >= 0.4:
        coverage_cond = "partial"
    else:
        coverage_cond = "minimal"

    return PredictionExplanation(
        ticker=ticker,
        effective_date=effective_date,
        baseline_direction=baseline_dir,
        baseline_probability_up=baseline_prob,
        augmented_direction=augmented_dir,
        augmented_probability_up=augmented_prob,
        prediction_delta=delta,
        delta_interpretation=delta_interp,
        top_contributors=contributors[:8],  # Top 8
        confidence_score=coverage_score,
        coverage_condition=coverage_cond,
        degraded=augmented_prob is None,
        degraded_reason="no_alternative_data" if augmented_prob is None else "",
    )


def _infer_source(feature_name: str) -> str:
    """Infer the data source from feature name prefix."""
    if feature_name.startswith("text_"):
        return "text"
    elif feature_name.startswith("vision_"):
        return "vision"
    elif feature_name.startswith("product_"):
        return "product"
    elif feature_name.startswith("ret_") or feature_name.startswith("vol_") or feature_name.startswith("volume_"):
        return "market"
    return "market"
