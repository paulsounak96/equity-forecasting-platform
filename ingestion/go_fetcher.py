"""Go-based concurrent fetcher integration.

Wraps the existing Go scraper binary to fetch URLs in parallel with
rate limiting, retries, and exponential backoff — then parses the
results back into Python for the ingestion modules.

Advantages over Python-only fetching:
- True concurrency (goroutines, not threads or asyncio)
- Lower memory per connection
- Faster for batch URL fetching (5-10x on 20+ URLs)
- Built-in token-bucket rate limiting

Disadvantages:
- Requires Go binary to be compiled first
- Extra subprocess overhead for small jobs (1-3 URLs)
- Less flexible for API-specific auth (e.g., PRAW OAuth)

Usage:
    from ingestion.go_fetcher import GoFetcher
    fetcher = GoFetcher()
    results = fetcher.fetch_urls(["https://...", "https://..."])
"""
from __future__ import annotations

import json
import logging
import os
import platform
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

# Paths relative to project root
PROJECT_ROOT = Path(__file__).parent.parent
GO_SCRAPER_DIR = PROJECT_ROOT / "services" / "go-scraper"
GO_BINARY_NAME = "go-scraper.exe" if platform.system() == "Windows" else "go-scraper"
GO_BINARY_PATH = GO_SCRAPER_DIR / GO_BINARY_NAME


@dataclass
class GoFetchResult:
    """Result from fetching one URL via the Go binary."""
    url: str
    ok: bool
    status_code: int = 0
    html_path: str | None = None
    meta_path: str | None = None
    attempts: int = 0
    elapsed_ms: int = 0
    error: str | None = None
    content: str | None = None  # Loaded from html_path if available


@dataclass
class GoFetchBatchResult:
    """Result from a batch fetch operation."""
    total: int = 0
    succeeded: int = 0
    failed: int = 0
    results: list[GoFetchResult] = field(default_factory=list)
    method: str = "go_concurrent"


def is_go_binary_available() -> bool:
    """Check if the compiled Go binary exists."""
    return GO_BINARY_PATH.exists()


def compile_go_binary() -> bool:
    """Attempt to compile the Go scraper binary.

    Returns True if compilation succeeded, False otherwise.
    """
    try:
        result = subprocess.run(
            ["go", "build", "-o", str(GO_BINARY_PATH), "./cmd"],
            cwd=str(GO_SCRAPER_DIR),
            capture_output=True,
            text=True,
            timeout=60,
        )
        if result.returncode == 0:
            logger.info(f"Go binary compiled: {GO_BINARY_PATH}")
            return True
        else:
            logger.warning(f"Go compilation failed: {result.stderr}")
            return False
    except (FileNotFoundError, subprocess.TimeoutExpired) as e:
        logger.warning(f"Cannot compile Go binary: {e}")
        return False


class GoFetcher:
    """Wrapper around the Go concurrent URL fetcher binary."""

    def __init__(
        self,
        workers: int = 5,
        rps: float = 2.0,
        html_dir: str = "data/raw/go_fetch",
        metadata_dir: str = "data/raw/go_fetch/meta",
    ):
        self.workers = workers
        self.rps = rps
        self.html_dir = html_dir
        self.metadata_dir = metadata_dir

        # Ensure output dirs exist
        Path(html_dir).mkdir(parents=True, exist_ok=True)
        Path(metadata_dir).mkdir(parents=True, exist_ok=True)

    def is_available(self) -> bool:
        """Check if the Go fetcher can be used."""
        if is_go_binary_available():
            return True
        # Try to compile
        return compile_go_binary()

    def fetch_urls(self, urls: list[str]) -> GoFetchBatchResult:
        """Fetch a list of URLs using the Go concurrent fetcher.

        Writes URLs to a temp file, invokes the Go binary, parses JSON output.
        Returns structured results with content loaded from disk.
        """
        if not urls:
            return GoFetchBatchResult()

        if not self.is_available():
            logger.error("Go binary not available and compilation failed")
            return GoFetchBatchResult(
                total=len(urls), failed=len(urls),
                results=[GoFetchResult(url=u, ok=False, error="go_binary_unavailable") for u in urls],
            )

        # Write URLs to temp file
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".txt", delete=False, encoding="utf-8"
        ) as f:
            f.write("\n".join(urls))
            urls_file = f.name

        try:
            result = subprocess.run(
                [
                    str(GO_BINARY_PATH),
                    "--urls-file", urls_file,
                    "--workers", str(self.workers),
                    "--rps", str(self.rps),
                    "--html-dir", self.html_dir,
                    "--metadata-dir", self.metadata_dir,
                ],
                capture_output=True,
                text=True,
                timeout=120,
                cwd=str(PROJECT_ROOT),
            )

            if result.returncode != 0:
                logger.error(f"Go fetcher failed: {result.stderr}")
                return GoFetchBatchResult(
                    total=len(urls), failed=len(urls),
                    results=[GoFetchResult(url=u, ok=False, error="go_process_error") for u in urls],
                )

            # Parse JSON output
            try:
                output = json.loads(result.stdout)
            except json.JSONDecodeError:
                logger.error(f"Go fetcher produced invalid JSON: {result.stdout[:200]}")
                return GoFetchBatchResult(
                    total=len(urls), failed=len(urls),
                    results=[GoFetchResult(url=u, ok=False, error="invalid_json_output") for u in urls],
                )

            # Convert to our result type
            fetch_results = []
            for r in output.get("results", []):
                fr = GoFetchResult(
                    url=r.get("url", ""),
                    ok=r.get("ok", False),
                    status_code=r.get("status_code", 0),
                    html_path=r.get("html_path"),
                    meta_path=r.get("meta_path"),
                    attempts=r.get("attempts", 0),
                    elapsed_ms=r.get("elapsed_ms", 0),
                    error=r.get("error"),
                )

                # Load content from disk if available
                if fr.ok and fr.html_path and Path(fr.html_path).exists():
                    try:
                        fr.content = Path(fr.html_path).read_text(encoding="utf-8", errors="replace")
                    except Exception:
                        pass

                fetch_results.append(fr)

            return GoFetchBatchResult(
                total=output.get("total", len(urls)),
                succeeded=output.get("ok", 0),
                failed=output.get("failed", 0),
                results=fetch_results,
            )

        finally:
            # Clean up temp file
            try:
                os.unlink(urls_file)
            except OSError:
                pass


def generate_source_urls(ticker: str) -> dict[str, list[str]]:
    """Generate fetchable URLs for all alternative data sources.

    Returns a dict mapping source name to list of URLs the Go fetcher can grab.
    These are public endpoints that return useful data without authentication.
    """
    ticker_upper = ticker.upper()

    urls: dict[str, list[str]] = {}

    # Reddit JSON API (no auth needed for public subreddits)
    subreddits = ["stocks", "wallstreetbets", "investing", "options"]
    reddit_urls = []
    for sub in subreddits:
        reddit_urls.append(
            f"https://www.reddit.com/r/{sub}/search.json"
            f"?q={ticker_upper}&sort=new&t=week&limit=25&restrict_sr=on"
        )
    urls["reddit"] = reddit_urls

    # Finviz (main ticker page — contains all fundamental data)
    urls["finviz"] = [
        f"https://finviz.com/quote.ashx?t={ticker_upper}&ty=c&ta=1&p=d",
    ]

    # Finviz chart image
    urls["finviz_chart"] = [
        f"https://finviz.com/chart.ashx?t={ticker_upper}&ty=c&ta=1&p=d",
    ]

    # SEC EDGAR (submissions JSON — contains recent filings list)
    # CIK lookup for known tickers
    cik_map = {
        "AAPL": "0000320193", "MSFT": "0000789019", "GOOGL": "0001652044",
        "AMZN": "0001018724", "META": "0001326801", "TSLA": "0001318605",
        "NVDA": "0001045810", "LOGI": "0001032975", "SONY": "0000313838",
    }
    cik = cik_map.get(ticker_upper)
    if cik:
        urls["sec_edgar"] = [
            f"https://data.sec.gov/submissions/CIK{cik}.json",
        ]
    else:
        urls["sec_edgar"] = []

    # Yahoo Finance News (via unofficial JSON endpoint)
    urls["yahoo_news"] = [
        f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker_upper}?interval=1d&range=5d",
    ]

    return urls


def parse_reddit_json(content: str) -> list[dict]:
    """Parse Reddit JSON search results into post dicts."""
    posts = []
    try:
        data = json.loads(content)
        children = data.get("data", {}).get("children", [])
        for child in children:
            post_data = child.get("data", {})
            posts.append({
                "post_id": post_data.get("id", ""),
                "subreddit": post_data.get("subreddit", ""),
                "title": post_data.get("title", ""),
                "body": post_data.get("selftext", ""),
                "score": post_data.get("score", 0),
                "upvote_ratio": post_data.get("upvote_ratio", 0.5),
                "num_comments": post_data.get("num_comments", 0),
                "created_utc": post_data.get("created_utc", 0),
            })
    except (json.JSONDecodeError, KeyError, TypeError) as e:
        logger.debug(f"Reddit JSON parse error: {e}")
    return posts


def parse_sec_json(content: str) -> list[dict]:
    """Parse SEC EDGAR submissions JSON into filing records."""
    filings = []
    try:
        data = json.loads(content)
        recent = data.get("filings", {}).get("recent", {})
        forms = recent.get("form", [])
        dates = recent.get("filingDate", [])
        accessions = recent.get("accessionNumber", [])
        names = recent.get("primaryDocument", [])

        for i in range(min(10, len(forms))):
            if forms[i] in ("10-K", "10-Q", "8-K"):
                filings.append({
                    "filing_type": forms[i],
                    "filed_date": dates[i] if i < len(dates) else "",
                    "accession": accessions[i] if i < len(accessions) else "",
                    "document": names[i] if i < len(names) else "",
                })
    except (json.JSONDecodeError, KeyError, TypeError) as e:
        logger.debug(f"SEC JSON parse error: {e}")
    return filings
