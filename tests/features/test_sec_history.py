from datetime import date
from urllib.error import HTTPError

import pytest

from ingestion.filings import history


def test_history_reads_recent_and_older_sidecar(monkeypatch, tmp_path):
    sidecar = "CIK0000320193-submissions-001.json"
    recent = {
        "accessionNumber": ["0000320193-26-000001"],
        "form": ["8-K"], "filingDate": ["2026-06-10"],
        "acceptanceDateTime": ["2026-06-10T18:00:00.000Z"],
    }
    older = {
        "accessionNumber": ["0000320193-22-000001"],
        "form": ["10-K"], "filingDate": ["2022-06-10"],
    }
    payloads = {
        "CIK0000320193.json": {"filings": {"recent": recent, "files": [
            {"name": sidecar, "filingFrom": "2020-01-01", "filingTo": "2023-12-31"}
        ]}},
        sidecar: older,
    }
    calls = []

    def read(url, agent):
        calls.append(url)
        return payloads[url.rsplit("/", 1)[-1]]

    monkeypatch.setenv("SEC_USER_AGENT", "Research Test contact@example.org")
    monkeypatch.setattr(history, "_read_url", read)
    monkeypatch.setattr(history.time, "sleep", lambda _: None)
    rows = history.fetch_submission_history("AAPL", date(2022, 1, 1), date(2026, 12, 1), tmp_path)
    assert [row.form for row in rows] == ["10-K", "8-K"]
    assert rows[0].acceptance_datetime is None
    assert rows[0].source_file == sidecar
    assert len(calls) == 2

    history.fetch_submission_history("AAPL", date(2022, 1, 1), date(2026, 12, 1), tmp_path)
    assert len(calls) == 2  # Reuses only the dated, ignored raw cache.


def test_history_needs_contact_identity(monkeypatch, tmp_path):
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    with pytest.raises(RuntimeError, match="SEC_USER_AGENT"):
        history.fetch_submission_history("AAPL", date(2022, 1, 1), date(2026, 1, 1), tmp_path)


def test_truncated_required_columns_fail():
    payload = {"accessionNumber": ["0000320193-26-000001"], "form": [],
               "filingDate": ["2026-01-01"]}
    with pytest.raises(ValueError, match="Unequal"):
        history.parse_submissions(payload, "AAPL", "0000320193",
                                  "CIK0000320193-submissions-001.json", "now",
                                  date(2020, 1, 1), date(2026, 12, 1))


def test_sec_access_denial_stops_backfill(monkeypatch, tmp_path):
    monkeypatch.setenv("SEC_USER_AGENT", "Research Test contact@example.org")
    monkeypatch.setattr(history.time, "sleep", lambda _: None)

    def deny(url, agent):
        raise HTTPError(url, 429, "Too Many Requests", {}, None)

    monkeypatch.setattr(history, "_read_url", deny)
    with pytest.raises(RuntimeError, match="SEC access denied"):
        history.fetch_submission_history("AAPL", date(2022, 1, 1), date(2026, 1, 1), tmp_path)
