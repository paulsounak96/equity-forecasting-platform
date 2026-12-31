"""Optional Python wrapper around the concurrent Go HTTP fetcher.

The live research flow calls the source adapters directly. This wrapper is for
generic batches whose URLs and access rules are supplied by the caller.
"""
from __future__ import annotations

import json
import logging
import math
import os
import platform
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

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
        go = shutil.which("go")
        if go is None and platform.system() == "Windows":
            candidate = Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Go/bin/go.exe"
            go = str(candidate) if candidate.exists() else None
        if go is None:
            return False

        cache_dir = PROJECT_ROOT / ".go-cache"
        cache_dir.mkdir(exist_ok=True)
        env = os.environ.copy()
        env["GOCACHE"] = str(cache_dir)
        result = subprocess.run(
            [go, "build", "-o", str(GO_BINARY_PATH), "./cmd"],
            cwd=str(GO_SCRAPER_DIR),
            env=env,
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
        if workers < 1 or workers > 64 or not math.isfinite(rps) or rps <= 0 or rps > 1000:
            raise ValueError("workers must be 1..64 and rps must be finite and in (0, 1000]")
        self.workers = workers
        self.rps = rps
        self.html_dir = html_dir
        self.metadata_dir = metadata_dir

        Path(html_dir).mkdir(parents=True, exist_ok=True)
        Path(metadata_dir).mkdir(parents=True, exist_ok=True)

    def is_available(self) -> bool:
        """Check if the Go fetcher can be used."""
        if is_go_binary_available():
            return True
        return compile_go_binary()

    def fetch_urls(self, urls: list[str]) -> GoFetchBatchResult:
        """Fetch URLs in one Go process and read successful response bodies."""
        if not urls:
            return GoFetchBatchResult()

        if not self.is_available():
            logger.error("Go binary not available and compilation failed")
            return GoFetchBatchResult(
                total=len(urls), failed=len(urls),
                results=[GoFetchResult(url=u, ok=False, error="go_binary_unavailable") for u in urls],
            )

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

            try:
                output = json.loads(result.stdout)
            except json.JSONDecodeError:
                logger.error(f"Go fetcher produced invalid JSON: {result.stdout[:200]}")
                return GoFetchBatchResult(
                    total=len(urls), failed=len(urls),
                    results=[GoFetchResult(url=u, ok=False, error="invalid_json_output") for u in urls],
                )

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
            try:
                os.unlink(urls_file)
            except OSError:
                pass
