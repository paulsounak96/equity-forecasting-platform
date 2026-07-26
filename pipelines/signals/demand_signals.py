"""demand_signals.py — Cross-sectional demand signal extraction from a single scrape batch.

Computes:
  1. discount_prevalence — fraction of products with sale_price < list_price
  2. median_discount_depth — median percentage discount among discounted products
  3. unavailable_share — fraction of products with out-of-stock signals
  4. active_category_count — number of distinct categories
  5. normalized_entropy_over_categories — SKU distribution entropy
  6. top_category_share — proportion of products in most common category

All denominators are explicit; min_support guards emit null + flag when
sample sizes are too small.
"""
from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field


# Minimum support thresholds
MIN_SUPPORT_DISCOUNT = 5
MIN_SUPPORT_AVAILABILITY = 5

# Keywords indicating unavailability (case-insensitive)
_UNAVAILABLE_TOKENS = [
    "currently unavailable",
    "out of stock",
    "unavailable",
    "not available",
    "temporarily out of stock",
]


@dataclass
class DemandSignals:
    """Company-level demand signals from one scrape batch."""

    # Discount signals
    discount_prevalence: float | None = None
    median_discount_depth: float | None = None
    discount_support_count: int = 0
    discount_low_support: bool = False

    # Availability signals
    unavailable_share: float | None = None
    availability_support_count: int = 0
    availability_low_support: bool = False

    # SKU diversity signals
    active_category_count: int = 0
    normalized_entropy_over_categories: float | None = None
    top_category_share: float | None = None
    total_products: int = 0


def compute_demand_signals(products: list[dict]) -> DemandSignals:
    """Compute cross-sectional demand signals from a list of product dicts.

    Expected product dict keys:
        - list_price: float | None
        - sale_price: float | None  (or current_price)
        - availability: str | None
        - category_path: str | None
    """
    signals = DemandSignals(total_products=len(products))

    # --- Discount prevalence and depth ---
    products_with_both_prices = []
    for p in products:
        list_price = p.get("list_price")
        sale_price = p.get("sale_price") or p.get("current_price")
        if list_price is not None and sale_price is not None:
            if list_price > 0:
                products_with_both_prices.append((list_price, sale_price))

    signals.discount_support_count = len(products_with_both_prices)

    if signals.discount_support_count < MIN_SUPPORT_DISCOUNT:
        signals.discount_low_support = True
    else:
        discounted = [
            (lp, sp) for lp, sp in products_with_both_prices if sp < lp
        ]
        signals.discount_prevalence = len(discounted) / len(products_with_both_prices)

        if discounted:
            depths = [(lp - sp) / lp for lp, sp in discounted]
            signals.median_discount_depth = statistics.median(depths)
        else:
            signals.median_discount_depth = 0.0

    # --- Availability proxy ---
    products_with_availability = []
    unavailable_count = 0
    for p in products:
        avail_text = p.get("availability") or ""
        if avail_text.strip():
            products_with_availability.append(avail_text)
            if any(token in avail_text.lower() for token in _UNAVAILABLE_TOKENS):
                unavailable_count += 1

    signals.availability_support_count = len(products_with_availability)

    if signals.availability_support_count < MIN_SUPPORT_AVAILABILITY:
        signals.availability_low_support = True
    else:
        signals.unavailable_share = unavailable_count / len(products_with_availability)

    # --- SKU diversity per category ---
    categories: list[str] = []
    for p in products:
        cat = p.get("category_path")
        if cat and cat.strip():
            categories.append(cat.strip())

    if categories:
        from collections import Counter

        cat_counts = Counter(categories)
        signals.active_category_count = len(cat_counts)
        total = sum(cat_counts.values())
        signals.top_category_share = max(cat_counts.values()) / total

        # Normalized Shannon entropy
        if len(cat_counts) > 1:
            entropy = 0.0
            for count in cat_counts.values():
                p_i = count / total
                if p_i > 0:
                    entropy -= p_i * math.log2(p_i)
            max_entropy = math.log2(len(cat_counts))
            signals.normalized_entropy_over_categories = entropy / max_entropy if max_entropy > 0 else 0.0
        else:
            signals.normalized_entropy_over_categories = 0.0

    return signals
