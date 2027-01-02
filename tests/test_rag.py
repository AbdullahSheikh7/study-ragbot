import copy
import hashlib
import io
import math
import re
import zipfile
from types import SimpleNamespace

import pytest
from pinecone.errors import NotFoundError

from app.config import Settings
from app.rag import (
    SUPPORTED_EXTENSIONS,
    Chunk,
    DocumentError,
    RagStore,
    StoreError,
    chunk_document,
    create_pinecone_index,
    split_text,
)

DIM = 64

_WORD_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_PRESENTATION_NS = "http://schemas.openxmlformats.org/presentationml/2006/main"
_DRAWING_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
_OFFICE_REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_PACKAGE_REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"


def _zip_bytes(parts: dict[str, str]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in parts.items():
            archive.writestr(name, content)
    return buffer.getvalue()


def _docx_bytes() -> bytes:
    document = (
        f'<w:document xmlns:w="{_WORD_NS}"><w:body>'
        "<w:p><w:r><w:t>Cells are the basic unit of life.</w:t></w:r></w:p>"
        "<w:tbl><w:tr><w:tc><w:p><w:r><w:t>Nucleus</w:t></w:r></w:p></w:tc>"
        "</w:tr></w:tbl>"
        "</w:body></w:document>"
    )
    return _zip_bytes({"word/document.xml": document})


def _pptx_bytes() -> bytes:
    slides = [
        "Chloroplasts capture energy from sunlight.",
        "Mitochondria release energy from nutrients.",
    ]
    parts = {
        "ppt/presentation.xml": (
            f'<p:presentation xmlns:p="{_PRESENTATION_NS}" '
            f'xmlns:r="{_OFFICE_REL_NS}"><p:sldIdLst>'
            '<p:sldId id="256" r:id="rId1"/>'
            '<p:sldId id="257" r:id="rId2"/>'
            "</p:sldIdLst></p:presentation>"
        ),
        "ppt/_rels/presentation.xml.rels": (
            f'<Relationships xmlns="{_PACKAGE_REL_NS}">'
            '<Relationship Id="rId1" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" '
            'Target="slides/slide1.xml"/>'
            '<Relationship Id="rId2" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" '
            'Target="slides/slide2.xml"/>'
            "</Relationships>"
        ),
    }
    for number, text in enumerate(slides, start=1):
        parts[f"ppt/slides/slide{number}.xml"] = (
            f'<p:sld xmlns:p="{_PRESENTATION_NS}" xmlns:a="{_DRAWING_NS}">'
            "<p:spTree><p:sp><p:nvSpPr><p:nvPr/></p:nvSpPr>"
            "<p:txBody><a:p><a:r>"
            f"<a:t>{text}</a:t>"
            "</a:r></a:p></p:txBody></p:sp></p:spTree></p:sld>"
        )
    return _zip_bytes(parts)


def _embed_one(text: str) -> list[float]:
    vector = [0.0] * DIM
    for token in re.findall(r"[a-z0-9]+", text.lower()):
        bucket = hashlib.sha256(token.encode()).digest()[0] % DIM
        vector[bucket] += 1.0
    norm = math.sqrt(sum(value * value for value in vector)) or 1.0
    return [value / norm for value in vector]


async def fake_embedder(texts: list[str]) -> list[list[float]]:
    return [_embed_one(text) for text in texts]


def _cosine(left: list[float], right: list[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if not left_norm or not right_norm:
        return 0.0
    return dot / (left_norm * right_norm)


class FakeIndex:
    """In-memory stand-in for a Pinecone Index."""

    def __init__(self) -> None:
        self.namespaces: dict[str, dict[str, dict]] = {}

    def upsert(self, *, vectors, namespace: str = "", **kwargs) -> None:
        bucket = self.namespaces.setdefault(namespace, {})
        for vector in vectors:
            bucket[vector["id"]] = {
                "values": list(vector["values"]),
                "metadata": copy.deepcopy(vector.get("metadata") or {}),
            }

    def delete(self, *, ids=None, delete_all=False, filter=None, namespace: str = "", **kwargs) -> None:
        if namespace not in self.namespaces:
            raise NotFoundError("Namespace not found")
        bucket = self.namespaces.get(namespace)
        if not bucket:
            return
        if delete_all:
            self.namespaces[namespace] = {}
            return
        if ids:
            for vector_id in ids:
                bucket.pop(vector_id, None)
            return
        if filter and isinstance(filter.get("source"), dict):
            source = filter["source"].get("$eq")
            for vector_id, item in list(bucket.items()):
                if item["metadata"].get("source") == source:
                    bucket.pop(vector_id, None)

    def query(self, *, vector, top_k: int, namespace: str = "", include_metadata=False, **kwargs):
        if namespace not in self.namespaces:
            raise NotFoundError("Namespace not found")
        bucket = self.namespaces.get(namespace, {})
        matches = []
        for vector_id, item in bucket.items():
            metadata = copy.deepcopy(item["metadata"]) if include_metadata else None
            matches.append(
                SimpleNamespace(
                    id=vector_id,
                    score=_cosine(vector, item["values"]),
                    metadata=metadata,
                )
            )
        matches.sort(key=lambda match: match.score, reverse=True)
        return SimpleNamespace(matches=matches[:top_k])

    def list(self, *, namespace: str = "", limit=None, **kwargs):
        if namespace not in self.namespaces:
            raise NotFoundError("Namespace not found")
        ids = list(self.namespaces.get(namespace, {}))
        page_size = limit or 100
        for start in range(0, len(ids), page_size):
            yield SimpleNamespace(
                vectors=[
                    SimpleNamespace(id=vector_id)
                    for vector_id in ids[start : start + page_size]
                ]
            )

    def fetch(self, *, ids, namespace: str = "", **kwargs):
        if namespace not in self.namespaces:
            raise NotFoundError("Namespace not found")
        bucket = self.namespaces.get(namespace, {})
        return SimpleNamespace(
            vectors={
                vector_id: SimpleNamespace(
                    id=vector_id,
                    metadata=copy.deepcopy(bucket[vector_id]["metadata"]),
                )
                for vector_id in ids
                if vector_id in bucket
            }
        )


@pytest.fixture
def index():
    return FakeIndex()


@pytest.fixture
def store(index):
    return RagStore(index, fake_embedder)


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


def test_chunk_document_extracts_docx_text_and_tables():
    settings = Settings(_env_file=None)
    chunks = chunk_document("biology.docx", _docx_bytes(), settings)

    assert chunks
    assert all(chunk.source == "biology.docx" for chunk in chunks)
    assert all(chunk.page is None for chunk in chunks)
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))
    text = " ".join(chunk.text for chunk in chunks)
    assert "Cells are the basic unit of life." in text
    assert "Nucleus" in text


def test_chunk_document_extracts_pptx_slides_with_page_numbers():
    settings = Settings(_env_file=None)
    chunks = chunk_document("slides.pptx", _pptx_bytes(), settings)

    assert {chunk.page for chunk in chunks} == {1, 2}
    by_page = {chunk.page: chunk.text for chunk in chunks}
    assert "Chloroplasts" in by_page[1]
    assert "Mitochondria" in by_page[2]
    assert all(chunk.source == "slides.pptx" for chunk in chunks)


def test_office_extensions_are_supported_and_bad_files_are_reported():
    settings = Settings(_env_file=None)
    assert {".doc", ".docx", ".ppt", ".pptx"} <= SUPPORTED_EXTENSIONS
    for filename in ("notes.doc", "slides.ppt"):
        with pytest.raises(DocumentError, match="Could not read Office document"):
            chunk_document(filename, b"not an Office document", settings)


async def test_index_is_idempotent_and_replaces_stale_chunks(store, index):
    original = Chunk("cells are the basic unit of life", "biology.txt", None, 0)
    assert await store.index_chunks("biology", [original]) == 1
    assert await store.index_chunks("biology", [original]) == 1
    assert len(index.namespaces["biology"]) == 1

    three_chunks = [
        Chunk("one", "biology.txt", None, 0),
        Chunk("two", "biology.txt", None, 1),
        Chunk("three", "biology.txt", None, 2),
    ]
    assert await store.index_chunks("biology", three_chunks) == 3
    assert len(index.namespaces["biology"]) == 3

    replacement = [Chunk("replacement text", "biology.txt", None, 0)]
    assert await store.index_chunks("biology", replacement) == 1
    assert len(index.namespaces["biology"]) == 1

    stored = next(iter(index.namespaces["biology"].values()))
    assert stored["metadata"]["text"] == "replacement text"


async def test_search_filters_by_domain_and_returns_sources(store):
    shared_text = "photosynthesis converts sunlight into chemical energy in plants"
    await store.index_chunks(
        "biology",
        [Chunk(shared_text, "biology.txt", 2, 0)],
    )
    await store.index_chunks(
        "physics",
        [Chunk("newton laws describe motion and forces", "physics.txt", None, 0)],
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
    assert physics[0].chunk_index == 0

    assert missing == []


async def test_domain_stats_counts_vectors_and_unique_sources(store):
    await store.index_chunks(
        "biology",
        [
            Chunk("one", "a.txt", None, 0),
            Chunk("two", "a.txt", None, 1),
            Chunk("three", "b.txt", None, 0),
        ],
    )
    await store.index_chunks("physics", [Chunk("four", "c.txt", None, 0)])

    assert await store.domain_stats("biology") == (3, 2)
    assert await store.domain_stats("physics") == (1, 1)
    assert await store.domain_stats("history") == (0, 0)


def test_pinecone_index_requires_api_key_configuration():
    with pytest.raises(StoreError, match="PINECONE_API_KEY"):
        create_pinecone_index(Settings(_env_file=None, pinecone_api_key=""))


def test_create_pinecone_index_creates_missing_index(monkeypatch):
    import app.rag as rag_module

    calls = []

    class FakePinecone:
        def __init__(self, api_key):
            calls.append(("init", api_key))

        def has_index(self, name):
            calls.append(("has", name))
            return False

        def create_index(self, **kwargs):
            calls.append(("create", kwargs))
            return object()

        def index(self, name):
            calls.append(("index", name))
            return "opened-index"

    monkeypatch.setattr(rag_module, "Pinecone", FakePinecone)
    settings = Settings(
        _env_file=None,
        pinecone_api_key="pinecone-key",
        pinecone_index_name="ragbot",
        pinecone_cloud="gcp",
        pinecone_region="us-central1",
        embedding_dimension=768,
    )

    assert rag_module.create_pinecone_index(settings) == "opened-index"
    assert calls[0] == ("init", "pinecone-key")
    assert calls[1] == ("has", "ragbot")
    create_call = calls[2][1]
    assert create_call["name"] == "ragbot"
    assert create_call["dimension"] == 768
    assert create_call["metric"] == "cosine"
    assert create_call["spec"]["cloud"] == "gcp"
    assert create_call["spec"]["region"] == "us-central1"
    assert calls[-1] == ("index", "ragbot")


def test_create_pinecone_index_reuses_existing_index(monkeypatch):
    import app.rag as rag_module

    calls = []

    class FakePinecone:
        def __init__(self, api_key):
            pass

        def has_index(self, name):
            calls.append(("has", name))
            return True

        def create_index(self, **kwargs):
            calls.append(("create", kwargs))
            return object()

        def index(self, name):
            calls.append(("index", name))
            return "opened-index"

    monkeypatch.setattr(rag_module, "Pinecone", FakePinecone)
    settings = Settings(
        _env_file=None, pinecone_api_key="pinecone-key", pinecone_index_name="ragbot"
    )

    assert rag_module.create_pinecone_index(settings) == "opened-index"
    assert calls == [("has", "ragbot"), ("index", "ragbot")]
