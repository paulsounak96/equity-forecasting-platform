"""vision_signals.py — Cross-sectional image quality and richness signals.

Computes from one scrape batch (per company):
  1. image_quality_mean — average quality score across products
  2. low_quality_share — fraction below quality threshold
  3. image_count_median — median images per product

v1 uses lightweight heuristics (image count, resolution proxy).
Full CV-based quality scoring (blur, brightness) deferred to v2.
"""
from __future__ import annotations

import statistics
from dataclasses import dataclass


# Thresholds
MIN_IMAGES_FOR_QUALITY = 3  # minimum images to consider "rich"
LOW_QUALITY_THRESHOLD = 0.4  # below this quality score = low quality


@dataclass
class VisionSignals:
    """Company-level vision/image signals from one scrape batch."""

    image_quality_mean: float | None = None
    low_quality_share: float | None = None
    image_count_median: float | None = None
    vision_support_count: int = 0
    vision_low_support: bool = False


def _image_quality_score(product: dict) -> float | None:
    """Compute a heuristic image quality score in [0, 1] for a product.

    v1 heuristic:
      - score = min(image_count / 6.0, 1.0)  (more images = richer listing)
      - Bonus for high-resolution indicators if available

    Returns None if no image information is available.
    """
    image_urls = product.get("image_urls") or []
    image_count = product.get("image_count")

    if image_count is None and not image_urls:
        return None

    count = image_count if image_count is not None else len(image_urls)
    if count == 0:
        return 0.0

    # Normalize: 6+ images = perfect score
    return min(count / 6.0, 1.0)


def compute_vision_signals(products: list[dict]) -> VisionSignals:
    """Compute cross-sectional vision/image signals from product dicts.

    Expected product dict keys:
        - image_urls: list[str] | None
        - image_count: int | None
    """
    signals = VisionSignals()

    quality_scores: list[float] = []
    image_counts: list[int] = []

    for p in products:
        score = _image_quality_score(p)
        if score is not None:
            quality_scores.append(score)

        count = p.get("image_count")
        if count is None:
            urls = p.get("image_urls") or []
            if urls:
                count = len(urls)
        if count is not None:
            image_counts.append(count)

    signals.vision_support_count = len(quality_scores)

    if signals.vision_support_count < 3:
        signals.vision_low_support = True
    else:
        signals.image_quality_mean = statistics.mean(quality_scores)
        signals.low_quality_share = sum(
            1 for s in quality_scores if s < LOW_QUALITY_THRESHOLD
        ) / len(quality_scores)

    if image_counts:
        signals.image_count_median = statistics.median(image_counts)

    return signals
