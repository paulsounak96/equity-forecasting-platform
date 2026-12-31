from ingestion.filings import FilingRecord
from features.text_features import compute_text_features


def test_filing_counts_respect_effective_date():
    filings = [
        FilingRecord("a", "AAPL", "0000320193", "8-K", "2026-06-20"),
        FilingRecord("b", "AAPL", "0000320193", "10-Q", "2026-06-10"),
        FilingRecord("c", "AAPL", "0000320193", "10-K", "2026-07-01"),
    ]

    batch = compute_text_features(effective_date="2026-06-30", filing_records=filings)

    assert batch.ticker == "AAPL"
    assert batch.sec_8k_count_30d == 1
    assert batch.sec_10q_count_30d == 1
    assert batch.sec_10k_count_30d == 0
    assert batch.sec_days_since_latest is not None
    assert 10 <= batch.sec_days_since_latest <= 11
    assert batch.sec_sentiment_mean is None
    assert batch.sentiment_mean is None
    assert batch.metadata.missingness["no_filing_text"] is True
