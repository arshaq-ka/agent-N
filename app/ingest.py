"""Scrape the YTI website's program, facility, and contact pages."""

import json
import logging
from pathlib import Path
import time
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)
BASE_URL = "https://ytincubator.com/"
PAGES = (
    "index.php",
    "about-us.php",
    "Medtech.php",
    "sparsh.php",
    "ETA.php",
    "sisfs.php",
    "msme.php",
    "facilities.php",
    "cleanrooms.php",
    "clinical-trial-facility.php",
    "additive-manufacturing-facilities.php",
    "subtractive-manufacturing.php",
    "plastic-injection-moulding.php",
    "electronics-workbench.php",
    "pcb-manufacturing-assembly.php",
    "software-integration.php",
    "analytical-facility.php",
    "bioprinting-facility.php",
    "micro-fluidics-facility.php",
    "events.php",
    "connect.php",
)


def extract_page(html: str) -> tuple[str, str]:
    """Return a page's title and main readable text without shared chrome."""
    soup = BeautifulSoup(html, "html.parser")
    title_element = soup.title
    title = title_element.get_text(" ", strip=True) if title_element else ""

    for element in soup.select("nav, header, footer, script, style"):
        element.decompose()

    content = soup.find("main") or soup.body or soup
    text = content.get_text(" ", strip=True)
    return title, text


def scrape_pages(
    output_dir: Path = Path("data/pages"),
    timeout: float = 10,
    delay_seconds: float = 1,
) -> int:
    """Fetch each configured page and save its URL, title, and text as JSON."""
    if timeout <= 0:
        raise ValueError("timeout must be positive.")
    if delay_seconds < 0:
        raise ValueError("delay_seconds cannot be negative.")

    output_dir.mkdir(parents=True, exist_ok=True)
    saved_count = 0
    for index, slug in enumerate(PAGES):
        url = urljoin(BASE_URL, slug)
        try:
            response = requests.get(url, timeout=timeout)
            response.raise_for_status()
            title, text = extract_page(response.text)
            page_data = {"url": url, "title": title, "text": text}
            output_path = output_dir / f"{Path(slug).stem}.json"
            output_path.write_text(
                json.dumps(page_data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            saved_count += 1
            logger.info("Saved scraped page %s", output_path)
        except requests.RequestException as exc:
            logger.warning("Failed to fetch %s: %s", url, exc)
        except OSError as exc:
            logger.warning("Failed to save content for %s: %s", url, exc)
        finally:
            if index < len(PAGES) - 1:
                time.sleep(delay_seconds)

    return saved_count


def main() -> None:
    """Scrape the configured page list into `data/pages`."""
    logging.basicConfig(level=logging.INFO)
    count = scrape_pages()
    logger.info("Saved %s of %s pages.", count, len(PAGES))


if __name__ == "__main__":
    main()
