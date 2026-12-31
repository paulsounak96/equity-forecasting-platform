from pipelines.signals.resolver import resolve_ticker, supported_tickers


def test_supported_tickers_resolve():
    tickers = supported_tickers()
    assert "AAPL" in tickers
    assert all(resolve_ticker(ticker) is not None for ticker in tickers)


def test_ticker_resolution_normalizes_case_and_rejects_unknown():
    assert resolve_ticker(" aapl ").ticker == "AAPL"
    assert resolve_ticker("UNKNOWN") is None
