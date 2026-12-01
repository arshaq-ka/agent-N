"""Top-four retrieval regression checks against the local YTI Chroma index."""

from pathlib import Path
from urllib.parse import urlparse

import pytest

from app.knowledge import search

QUESTIONS: tuple[tuple[str, str], ...] = (
    ("Which scheme gives seed funding?", "sisfs.php"),
    ("Where can I make a PCB?", "pcb-manufacturing-assembly.php"),
    ("Do you have a clinical trial facility?", "clinical-trial-facility.php"),
    ("What is the MedTech incubation program?", "Medtech.php"),
    ("What support is available through BIRAC ETA?", "ETA.php"),
    ("What support does YTI offer under MSME?", "msme.php"),
    ("What facilities are available at YTI?", "facilities.php"),
    ("Where can medical devices be made in cleanrooms?", "cleanrooms.php"),
    ("What equipment is available for bioprinting?", "bioprinting-facility.php"),
    ("Where can I use CNC machining?", "subtractive-manufacturing.php"),
)


def test_expected_pages_appear_in_top_four() -> None:
    """Report the top-four retrieval pass rate without invoking an LLM."""
    page_dir = Path("data/pages")
    if not page_dir.is_dir() or not any(page_dir.glob("*.json")):
        pytest.skip(
            "Scrape pages and build the Chroma index before running retrieval checks."
        )

    first_question = QUESTIONS[0][0]
    first_results = search(first_question, k=4)
    if not first_results:
        pytest.skip(
            "The YTI Chroma collection is empty; run `python -m app.knowledge` first."
        )

    passed = 0
    failures: list[str] = []
    for index, (question, expected_page) in enumerate(QUESTIONS):
        results = first_results if index == 0 else search(question, k=4)
        expected_name = expected_page.lower()
        found = any(
            Path(urlparse(str(result["source_url"])).path).name.lower()
            == expected_name
            for result in results
        )
        if found:
            passed += 1
        else:
            failures.append(f"{question!r} expected {expected_page}")

    pass_rate = passed / len(QUESTIONS)
    print(f"\nTop-4 retrieval pass rate: {passed}/{len(QUESTIONS)} ({pass_rate:.0%})")
    for failure in failures:
        print(f"FAIL: {failure}")

    assert not failures, "\n".join(failures)
