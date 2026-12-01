"""Tests for fixed-page YTI scraping and HTML text extraction."""

import json
from pathlib import Path

import requests
import pytest

from app import ingest


class FakeResponse:
    """Minimal requests response used by scraper tests."""

    text = (
        "<html><head><title>YTI title</title><style>.x {}</style></head>"
        "<body><header>Header text</header><nav>Nav text</nav>"
        "<main><h1>Main heading</h1><p>Main content</p>"
        "<script>hidden script</script></main><footer>Footer text</footer>"
        "</body></html>"
    )

    def raise_for_status(self) -> None:
        """Match the requests response interface."""


def test_scraper_saves_main_content_and_continues_after_request_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Write successful pages while logging and continuing on failed requests."""
    requested_urls = []
    sleep_calls = []

    def fake_get(url: str, timeout: float):
        requested_urls.append((url, timeout))
        if url.endswith("about-us.php"):
            raise requests.Timeout("request timed out")
        return FakeResponse()

    monkeypatch.setattr(ingest.requests, "get", fake_get)
    monkeypatch.setattr(ingest.time, "sleep", sleep_calls.append)

    saved = ingest.scrape_pages(tmp_path, timeout=7, delay_seconds=1)

    assert len(requested_urls) == len(ingest.PAGES)
    assert saved == len(ingest.PAGES) - 1
    assert len(sleep_calls) == len(ingest.PAGES) - 1
    assert sleep_calls == [1] * (len(ingest.PAGES) - 1)
    assert all(timeout == 7 for _, timeout in requested_urls)
    saved_page = json.loads((tmp_path / "index.json").read_text(encoding="utf-8"))
    assert saved_page == {
        "url": "https://ytincubator.com/index.php",
        "title": "YTI title",
        "text": "Main heading Main content",
    }
    assert not (tmp_path / "about-us.json").exists()
