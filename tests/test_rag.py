import hashlib
import math
import re

import chromadb
import pytest

from app.config import Settings
from app.rag import Chunk, DocumentError, RagStore, chunk_document, split_text

DIM = 64


def _embed_one(text: str) -> list[float]:
    vector = [0.0] * DIM
    for token in re.findall(r"[a-z0-9]+", text.lower()):
        bucket = hashlib.sha256(token.encode()).digest()[0] % DIM
        vector[bucket] += 1.0
    norm = math.sqrt(sum(value * value for value in vector)) or 1.0
    return [value / norm for value in vector]


async def fake_embedder(texts: list[str]) -> list[list[float]]:
    return [_embed_one(text) for text in texts]


@pytest.fixture
def store(tmp_path):
    client = chromadb.PersistentClient(path=str(tmp_path / "chroma"))
    return RagStore(client, "test_documents", fake_embedder)


def test_split_text_uses_overlap_and_progress():
    chunks = split_text("abcdefghijklmnopqrstuvwxyz", 10, 3)
    assert chunks == [
        "abcdefghij",
        "hijklmnopq",
        "opqrstuvwx",
        "vwxyz",
    ]
    assert chunks[0][-3:] == chunks[1][:3]


def test_chunk_document_prefers_boundaries_and_sets_metadata():
    settings = Settings(_env_file=None, chunk_size=100, chunk_overlap=20)
    text = ("Cells are the basic unit of life. " * 20).encode()
    chunks = chunk_document("notes.md", text, settings)

    assert len(chunks) > 1
    assert all(chunk.source == "notes.md" for chunk in chunks)
    assert all(chunk.page is None for chunk in chunks)
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))
    assert all(len(chunk.text) <= 100 for chunk in chunks)
    assert all(chunk.text.endswith(".") for chunk in chunks[:-1])


def test_chunk_document_rejects_bad_input():
    settings = Settings(_env_file=None)
    with pytest.raises(DocumentError, match="Unsupported file type"):
        chunk_document("script.exe", b"hello", settings)
    with pytest.raises(DocumentError, match="UTF-8"):
        chunk_document("notes.txt", b"\xff\xfe\x00", settings)
    with pytest.raises(DocumentError, match="No extractable text"):
        chunk_document("empty.txt", b"   \n\n", settings)


async def test_index_is_idempotent_and_replaces_stale_chunks(store):
    original = Chunk("cells are the basic unit of life", "biology.txt", None, 0)
    assert await store.index_chunks("biology", [original]) == 1
    assert await store.index_chunks("biology", [original]) == 1
    assert store.collection.count() == 1

    three_chunks = [
        Chunk("one", "biology.txt", None, 0),
        Chunk("two", "biology.txt", None, 1),
        Chunk("three", "biology.txt", None, 2),
    ]
    assert await store.index_chunks("biology", three_chunks) == 3
    assert store.collection.count() == 3

    replacement = [Chunk("replacement text", "biology.txt", None, 0)]
    assert await store.index_chunks("biology", replacement) == 1
    assert store.collection.count() == 1


async def test_search_filters_by_domain_and_returns_sources(store):
    shared_text = "photosynthesis converts sunlight into chemical energy in plants"
    await store.index_chunks(
        "biology",
        [Chunk(shared_text, "biology.txt", 2, 0)],
    )
    await store.index_chunks(
        "physics",
        [Chunk(shared_text, "physics.txt", None, 0)],
    )

    biology = await store.search("biology", "How does photosynthesis use sunlight?", 4)
    physics = await store.search("physics", "How does photosynthesis use sunlight?", 4)
    missing = await store.search("history", "How does photosynthesis use sunlight?", 4)

    assert len(biology) == 1
    assert biology[0].source == "biology.txt"
    assert biology[0].page == 2
    assert biology[0].index == 1
    assert biology[0].score > 0.2

    assert len(physics) == 1
    assert physics[0].source == "physics.txt"
    assert physics[0].page is None

    assert missing == []
