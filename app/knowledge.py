"""Build and query the persistent ChromaDB index for scraped YTI pages."""

import json
import logging
import os
from pathlib import Path
import re
from typing import Any

from chromadb import PersistentClient
from dotenv import load_dotenv

from app.models import RetrievedDocument

logger = logging.getLogger(__name__)
COLLECTION_NAME = "yti"
PAGES_DIR = Path("data/pages")
CHUNK_SIZE = 700
CHUNK_OVERLAP = 100


def _chunk_end(text: str, start: int, max_end: int, chunk_size: int) -> int:
    """Choose a paragraph, sentence, or word boundary for a chunk."""
    minimum_end = start + chunk_size // 2
    paragraph_matches = list(re.finditer(r"\n\s*\n", text[start:max_end]))
    paragraph_ends = [
        start + match.end()
        for match in paragraph_matches
        if start + match.end() >= minimum_end
    ]
    if paragraph_ends:
        return paragraph_ends[-1]

    section = text[start:max_end]
    sentence_ends = [
        start + match.end()
        for match in re.finditer(r'[.!?]["\')\]]*\s+', section)
        if start + match.end() >= minimum_end
    ]
    if sentence_ends:
        return sentence_ends[-1]

    word_boundary = text.rfind(" ", minimum_end, max_end)
    if word_boundary > start:
        return word_boundary
    return max_end


def split_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """Split text into overlapping chunks, preferring paragraph boundaries."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size.")

    text = text.strip()
    if not text:
        return []

    chunks: list[str] = []
    start = 0
    while start < len(text):
        max_end = min(start + chunk_size, len(text))
        end = max_end
        if max_end < len(text):
            end = _chunk_end(text, start, max_end, chunk_size)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(start + 1, end - overlap)
    return chunks


def _get_collection(chroma_dir: str | Path | None = None) -> Any:
    """Open the persistent YTI collection using Chroma's default embeddings."""
    load_dotenv()
    path = Path(chroma_dir or os.getenv("CHROMA_DIR", "data/chroma"))
    client = PersistentClient(path=str(path))
    return client.get_or_create_collection(name=COLLECTION_NAME)


def _read_chunks(pages_dir: Path) -> tuple[list[str], list[str], list[dict[str, str | int]]]:
    """Read page JSON and create indexed text, IDs, and required metadata."""
    if not pages_dir.is_dir():
        raise FileNotFoundError(f"Scraped page directory does not exist: {pages_dir}")

    documents: list[str] = []
    ids: list[str] = []
    metadatas: list[dict[str, str | int]] = []
    page_files = sorted(pages_dir.glob("*.json"))
    if not page_files:
        raise FileNotFoundError(f"No scraped JSON pages found in {pages_dir}")

    for page_file in page_files:
        try:
            page = json.loads(page_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Unable to read page file %s: %s", page_file, exc)
            continue

        source_url = page.get("url") if isinstance(page, dict) else None
        page_title = page.get("title") if isinstance(page, dict) else None
        text = page.get("text") if isinstance(page, dict) else None
        if not all(isinstance(value, str) for value in (source_url, page_title, text)):
            logger.warning("Skipping page file with invalid fields: %s", page_file)
            continue

        for chunk_index, chunk in enumerate(split_text(text)):
            documents.append(chunk)
            ids.append(f"{page_file.stem}-{chunk_index}")
            metadatas.append(
                {
                    "source_url": source_url,
                    "page_title": page_title,
                    "chunk_index": chunk_index,
                }
            )

    if not documents:
        raise ValueError(f"No non-empty page text could be indexed from {pages_dir}")
    return documents, ids, metadatas


def build_index(
    pages_dir: str | Path = PAGES_DIR,
    chroma_dir: str | Path | None = None,
) -> int:
    """Rebuild the persistent `yti` collection from scraped page JSON files."""
    documents, ids, metadatas = _read_chunks(Path(pages_dir))
    collection = _get_collection(chroma_dir)
    existing_ids = collection.get(include=[]).get("ids", [])
    if existing_ids:
        collection.delete(ids=existing_ids)
    collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
    logger.info("Indexed %s chunks from %s.", len(documents), pages_dir)
    return len(documents)


def _search(
    query: str,
    k: int,
    chroma_dir: str | Path | None = None,
) -> list[dict[str, str | float]]:
    """Search the persistent index at an optional configured storage path."""
    if k < 1:
        raise ValueError("k must be at least 1.")
    if not query.strip():
        return []

    collection = _get_collection(chroma_dir)
    if collection.count() == 0:
        return []
    facility_query = bool(
        re.search(
            r"\b(facilit\w*|manufactur\w*|cleanrooms?|machines?|cnc|pcb|"
            r"clinical trial|bioprint|micro[- ]fluid|laborator|workbench)\b",
            query,
            re.IGNORECASE,
        )
    )
    requested = max(k * 3, k) if facility_query else k
    result = collection.query(
        query_texts=[query],
        n_results=min(requested, collection.count()),
        include=["documents", "metadatas", "distances"],
    )
    documents = result.get("documents", [[]])[0]
    metadatas = result.get("metadatas", [[]])[0]
    distances = result.get("distances", [[]])[0]
    matches = [
        {
            "text": text,
            "source_url": metadata.get("source_url", ""),
            "distance": distance,
        }
        for text, metadata, distance in zip(documents, metadatas, distances)
        if text and metadata and distance is not None
    ]
    if not facility_query:
        return matches[:k]

    deduplicated: list[dict[str, str | float]] = []
    seen_urls: set[str] = set()
    ordered_matches = matches
    overview_page = "https://ytincubator.com/facilities.php"
    asks_for_overview = bool(
        re.search(
            r"\b(?:what|which|list)\b.{0,40}\bfacilit(?:y|ies)\b",
            query,
            re.IGNORECASE,
        )
    )
    if asks_for_overview:
        try:
            overview = collection.get(
                where={"source_url": overview_page},
                include=["documents", "metadatas"],
            )
            overview_documents = overview.get("documents", [])
            overview_metadatas = overview.get("metadatas", [])
            if overview_documents and overview_metadatas:
                ordered_matches = [
                    {
                        "text": overview_documents[0],
                        "source_url": str(
                            overview_metadatas[0].get("source_url", overview_page)
                        ),
                        "distance": 0.0,
                    }
                ] + ordered_matches
        except (TypeError, AttributeError):
            pass
    if overview_page in [str(match["source_url"]) for match in matches]:
        ordered_matches = (
            [next(match for match in matches if str(match["source_url"]) == overview_page)]
            + [match for match in matches if str(match["source_url"]) != overview_page]
        )
    for match in ordered_matches:
        source_url = str(match["source_url"])
        if source_url and source_url in seen_urls:
            continue
        seen_urls.add(source_url)
        deduplicated.append(match)
        if len(deduplicated) == k:
            break
    return deduplicated


def search(query: str, k: int = 6) -> list[dict[str, str | float]]:
    """Return up to `k` matching passages with their source and distance."""
    return _search(query, k)


class WebsiteKnowledge:
    """Adapt indexed search results to the agent's typed retrieval interface."""

    def __init__(self, chroma_dir: str):
        self._chroma_dir = chroma_dir

    def retrieve(self, query: str, limit: int = 5) -> list[RetrievedDocument]:
        """Return nearby website passages for the founder agent."""
        results = _search(query, limit, self._chroma_dir)
        return [
            RetrievedDocument(content=item["text"], source=item["source_url"])
            for item in results
            if isinstance(item["text"], str)
            and isinstance(item["source_url"], str)
            and isinstance(item["distance"], float | int)
            and item["distance"] <= 1.5
        ]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    build_index()
