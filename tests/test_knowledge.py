"""Tests for JSON chunking and persistent Chroma index operations."""

import json
from pathlib import Path

import pytest

from app import knowledge


class FakeCollection:
    """Keep vector records in memory for index and query tests."""

    def __init__(self):
        self.records: dict[str, tuple[str, dict[str, str | int]]] = {}

    def get(self, include=None):
        return {"ids": list(self.records)}

    def delete(self, ids):
        for record_id in ids:
            self.records.pop(record_id, None)

    def upsert(self, ids, documents, metadatas):
        for record_id, document, metadata in zip(ids, documents, metadatas):
            self.records[record_id] = (document, metadata)

    def count(self):
        return len(self.records)

    def query(self, query_texts, n_results, include):
        records = list(self.records.values())[:n_results]
        return {
            "documents": [[record[0] for record in records]],
            "metadatas": [[record[1] for record in records]],
            "distances": [[0.25 for _ in records]],
        }


class FakePersistentClient:
    """Return one in-memory collection and capture its name."""

    collection = FakeCollection()
    collection_name = None

    def __init__(self, path: str):
        self.path = path

    def get_or_create_collection(self, name: str):
        self.collection_name = name
        return self.collection


def test_split_text_prefers_paragraph_boundaries_and_overlaps():
    """Keep paragraphs intact when possible and bound chunk lengths."""
    first_paragraph = "A" * 400
    second_paragraph = "B" * 400

    chunks = knowledge.split_text(f"{first_paragraph}\n\n{second_paragraph}")

    assert chunks[0] == first_paragraph
    assert all(len(chunk) <= knowledge.CHUNK_SIZE for chunk in chunks)
    assert chunks[1].startswith(first_paragraph[-98:])


def test_build_index_and_search_return_source_metadata(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Index page JSON using collection `yti` and return sourced results."""
    pages_dir = tmp_path / "pages"
    pages_dir.mkdir()
    (pages_dir / "about-us.json").write_text(
        json.dumps(
            {
                "url": "https://ytincubator.com/about-us.php",
                "title": "About YTI",
                "text": "Yenepoya Technology Incubator supports healthcare innovation.",
            }
        ),
        encoding="utf-8",
    )
    FakePersistentClient.collection = FakeCollection()
    client_instances = []

    def make_client(path: str):
        client = FakePersistentClient(path)
        client_instances.append(client)
        return client

    monkeypatch.setattr(knowledge, "PersistentClient", make_client)
    monkeypatch.setattr(knowledge, "load_dotenv", lambda: None)

    indexed = knowledge.build_index(pages_dir, tmp_path / "chroma")
    results = knowledge._search("healthcare innovation", 4, tmp_path / "chroma")

    assert indexed == 1
    assert client_instances[0].collection_name == "yti"
    assert results == [
        {
            "text": "Yenepoya Technology Incubator supports healthcare innovation.",
            "source_url": "https://ytincubator.com/about-us.php",
            "distance": 0.25,
        }
    ]


def test_split_text_rejects_invalid_overlap():
    """Reject chunk settings that cannot advance through the text."""
    with pytest.raises(ValueError):
        knowledge.split_text("some text", chunk_size=10, overlap=10)
