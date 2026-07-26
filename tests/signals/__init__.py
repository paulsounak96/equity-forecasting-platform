"""Test fixtures for cross-sectional signal computation.

Provides deterministic test data with:
  - mixed discounted/non-discounted products
  - mixed availability statuses
  - mixed review dates and missing dates
  - mixed image richness
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone


def make_test_products() -> list[dict]:
    """Small deterministic product fixture."""
    return [
        # Discounted, in stock, rich images
        {
            "product_id": "B001",
            "brand": "Apple",
            "category_path": "Electronics",
            "list_price": 100.0,
            "sale_price": 80.0,
            "current_price": 80.0,
            "availability": "In Stock",
            "image_count": 6,
            "image_urls": [f"https://img.example.com/{i}.jpg" for i in range(6)],
        },
        # Discounted, in stock, minimal images
        {
            "product_id": "B002",
            "brand": "Apple",
            "category_path": "Electronics",
            "list_price": 200.0,
            "sale_price": 150.0,
            "current_price": 150.0,
            "availability": "In Stock",
            "image_count": 2,
            "image_urls": ["https://img.example.com/a.jpg", "https://img.example.com/b.jpg"],
        },
        # Not discounted, in stock
        {
            "product_id": "B003",
            "brand": "Apple",
            "category_path": "Accessories",
            "list_price": 50.0,
            "sale_price": 50.0,
            "current_price": 50.0,
            "availability": "In Stock",
            "image_count": 4,
            "image_urls": [f"https://img.example.com/{i}.jpg" for i in range(4)],
        },
        # Not discounted, OUT OF STOCK
        {
            "product_id": "B004",
            "brand": "Apple",
            "category_path": "Accessories",
            "list_price": 30.0,
            "sale_price": None,
            "current_price": 30.0,
            "availability": "Currently unavailable",
            "image_count": 1,
            "image_urls": ["https://img.example.com/x.jpg"],
        },
        # Missing prices entirely
        {
            "product_id": "B005",
            "brand": "Apple",
            "category_path": "Audio",
            "list_price": None,
            "sale_price": None,
            "current_price": None,
            "availability": "In Stock",
            "image_count": 3,
            "image_urls": [f"https://img.example.com/{i}.jpg" for i in range(3)],
        },
        # Discounted, out of stock variant
        {
            "product_id": "B006",
            "brand": "Apple",
            "category_path": "Audio",
            "list_price": 300.0,
            "sale_price": 210.0,
            "current_price": 210.0,
            "availability": "Out of stock",
            "image_count": 5,
            "image_urls": [f"https://img.example.com/{i}.jpg" for i in range(5)],
        },
    ]


def make_test_reviews(run_timestamp: datetime | None = None) -> list[dict]:
    """Small deterministic review fixture with mixed dates."""
    if run_timestamp is None:
        run_timestamp = datetime(2024, 6, 15, 12, 0, 0, tzinfo=timezone.utc)

    return [
        # Recent (within 7d) - positive
        {"review_id": "R001", "review_date": (run_timestamp - timedelta(days=2)).isoformat(), "star_rating": 5.0, "review_text": "Great product"},
        {"review_id": "R002", "review_date": (run_timestamp - timedelta(days=5)).isoformat(), "star_rating": 4.0, "review_text": "Good quality"},
        # Recent (within 30d) - mixed
        {"review_id": "R003", "review_date": (run_timestamp - timedelta(days=10)).isoformat(), "star_rating": 3.0, "review_text": "Average"},
        {"review_id": "R004", "review_date": (run_timestamp - timedelta(days=15)).isoformat(), "star_rating": 1.0, "review_text": "Terrible"},
        {"review_id": "R005", "review_date": (run_timestamp - timedelta(days=20)).isoformat(), "star_rating": 5.0, "review_text": "Love it"},
        {"review_id": "R006", "review_date": (run_timestamp - timedelta(days=25)).isoformat(), "star_rating": 4.0, "review_text": "Good"},
        # Older (outside 30d)
        {"review_id": "R007", "review_date": (run_timestamp - timedelta(days=45)).isoformat(), "star_rating": 2.0, "review_text": "Poor"},
        # Missing dates
        {"review_id": "R008", "review_date": None, "star_rating": 4.0, "review_text": "No date review"},
        {"review_id": "R009", "review_date": None, "star_rating": 5.0, "review_text": "Another no date"},
    ]
