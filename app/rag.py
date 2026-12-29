import asyncio
import hashlib
import io
import re
from collections import defaultdict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import chromadb
from openai import AsyncOpenAI
from pypdf import PdfReader

from .config import Settings

SUPPORTED_EXTENSIONS = {".txt", ".md", ".markdown", ".pdf"}
_WHITESPACE_RE = re.compile(r"[ \t]+")
_MANY_NEWLINES_RE = re.compile(r"\n{3,}")


class DocumentError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class Chunk:
    text: str
    source: str
    page: int | None
    chunk_index: int


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    index: int
    text: str
    source: str
    page: int | None
    chunk_index: int
    score: float


class EmbeddingClient:
    def __init__(self, client: AsyncOpenAI, model: str, batch_size: int = 64) -> None:
        self.client = client
        self.model = model
        self.batch_size = batch_size

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            response = await self.client.embeddings.create(
                model=self.model,
                input=batch,
                encoding_format="float",
            )
            data = list(response.data)
            indices = [getattr(item, "index", None) for item in data]
            if (
                data
                and all(isinstance(index, int) for index in indices)
                and len(set(indices)) == len(indices)
            ):
                data = [item for _, item in sorted(zip(indices, data), key=lambda pair: pair[0])]
            vectors.extend(list(item.embedding) for item in data)
        if len(vectors) != len(texts):
            raise RuntimeError("Embedding provider returned an unexpected number of vectors")
        return vectors


def create_chroma_client(settings: Settings):
    if settings.chroma_url:
        parsed = urlparse(settings.chroma_url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("CHROMA_URL must be an http(s) URL")
        return chromadb.HttpClient(
            host=parsed.hostname,
            port=parsed.port or (443 if parsed.scheme == "https" else 8000),
            ssl=parsed.scheme == "https",
        )
    Path(settings.chroma_path).mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=settings.chroma_path)


def _clean_text(text: str) -> str:
    text = text.replace("\x00", "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _WHITESPACE_RE.sub(" ", text)
    text = _MANY_NEWLINES_RE.sub("\n\n", text)
    return text.strip()


def split_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    text = _clean_text(text)
    if not text:
        return []
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be between 0 and chunk_size - 1")

    chunks: list[str] = []
    start = 0
    length = len(text)
    while start < length:
        hard_end = min(start + chunk_size, length)
        end = hard_end
        if hard_end < length:
            window = text[start:hard_end]
            boundary = window.rfind("\n\n")
            if boundary < chunk_size // 2:
                boundary = window.rfind("\n")
            if boundary < chunk_size // 2:
                boundary = max(window.rfind(". "), window.rfind("? "), window.rfind("! "))
            if boundary < chunk_size // 2:
                boundary = window.rfind(" ")
            if boundary >= chunk_size // 2:
                end = start + boundary + 1
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= length:
            break
        start = max(end - chunk_overlap, start + 1)
    return chunks


def chunk_document(filename: str, data: bytes, settings: Settings) -> list[Chunk]:
    source = Path(filename.replace("\\", "/")).name.strip()[:255]
    if not source:
        raise DocumentError("File name is missing")
    suffix = Path(source).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise DocumentError(
            f"Unsupported file type '{suffix or '(none)'}'. "
            "Upload .txt, .md, .markdown or .pdf files."
        )

    if suffix == ".pdf":
        try:
            reader = PdfReader(io.BytesIO(data))
            if reader.is_encrypted:
                try:
                    reader.decrypt("")
                except Exception as exc:
                    raise DocumentError(f"PDF '{source}' is password protected") from exc
            pages = [
                (page_number, page.extract_text() or "")
                for page_number, page in enumerate(reader.pages, start=1)
            ]
        except DocumentError:
            raise
        except Exception as exc:
            raise DocumentError(f"Could not read PDF '{source}': {exc}") from exc
    else:
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise DocumentError(f"'{source}' must be UTF-8 encoded text") from exc
        pages = [(None, text)]

    chunks: list[Chunk] = []
    for page, page_text in pages:
        pieces = split_text(page_text, settings.chunk_size, settings.chunk_overlap)
        for chunk_index, piece in enumerate(pieces):
            chunks.append(
                Chunk(text=piece, source=source, page=page, chunk_index=chunk_index)
            )
    if not chunks:
        raise DocumentError(f"No extractable text found in '{source}'")
    return chunks


def build_chunks(files: list[tuple[str, bytes]], settings: Settings) -> list[Chunk]:
    chunks: list[Chunk] = []
    for filename, data in files:
        chunks.extend(chunk_document(filename, data, settings))
    return chunks


def _chunk_id(domain: str, source: str, page: int | None, chunk_index: int) -> str:
    raw = f"{domain}\0{source}\0{page if page is not None else ''}\0{chunk_index}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class RagStore:
    def __init__(
        self,
        client,
        collection_name: str,
        embedder: Callable[[list[str]], Awaitable[list[list[float]]]],
    ) -> None:
        self.client = client
        self.collection = client.get_or_create_collection(
            name=collection_name,
            embedding_function=None,
            metadata={"hnsw:space": "cosine"},
        )
        self.embedder = embedder

    async def index_chunks(
        self,
        domain: str,
        chunks: list[Chunk],
        embedder: Callable[[list[str]], Awaitable[list[list[float]]]] | None = None,
    ) -> int:
        by_source: dict[str, list[Chunk]] = defaultdict(list)
        for chunk in chunks:
            by_source[chunk.source].append(chunk)

        total = 0
        for source, source_chunks in by_source.items():
            total += await self.replace_source(
                domain, source, source_chunks, embedder=embedder
            )
        return total

    async def replace_source(
        self,
        domain: str,
        source: str,
        chunks: list[Chunk],
        embedder: Callable[[list[str]], Awaitable[list[list[float]]]] | None = None,
    ) -> int:
        if not chunks:
            return 0

        ids = [_chunk_id(domain, c.source, c.page, c.chunk_index) for c in chunks]
        metadatas = [
            {
                "domain": domain,
                "source": c.source,
                "chunk_index": c.chunk_index,
                **({"page": c.page} if c.page is not None else {}),
            }
            for c in chunks
        ]
        active_embedder = embedder or self.embedder
        if active_embedder is None:
            raise RuntimeError("No embedding provider configured")
        embeddings = await active_embedder([c.text for c in chunks])
        documents = [c.text for c in chunks]

        def write() -> None:
            existing = self.collection.get(
                where={"$and": [{"domain": domain}, {"source": source}]},
                include=[],
            ).get("ids") or []
            stale = list(set(existing) - set(ids))
            if stale:
                self.collection.delete(ids=stale)
            for start in range(0, len(ids), 128):
                stop = start + 128
                self.collection.upsert(
                    ids=ids[start:stop],
                    embeddings=embeddings[start:stop],
                    documents=documents[start:stop],
                    metadatas=metadatas[start:stop],
                )

        await asyncio.to_thread(write)
        return len(ids)

    async def domain_stats(self, domain: str) -> tuple[int, int]:
        result = await asyncio.to_thread(
            self.collection.get,
            where={"domain": domain},
            include=["metadatas"],
        )
        ids = result.get("ids") or []
        metadatas = result.get("metadatas") or []
        sources = {
            str(metadata.get("source", "unknown"))
            for metadata in metadatas
            if metadata
        }
        return len(ids), len(sources)

    async def search(
        self,
        domain: str,
        query: str,
        top_k: int,
        embedder: Callable[[list[str]], Awaitable[list[list[float]]]] | None = None,
    ) -> list[RetrievedChunk]:
        active_embedder = embedder or self.embedder
        if active_embedder is None:
            raise RuntimeError("No embedding provider configured")
        query_vector = (await active_embedder([query]))[0]
        result = await asyncio.to_thread(
            self.collection.query,
            query_embeddings=[query_vector],
            n_results=top_k,
            where={"domain": {"$eq": domain}},
            include=["documents", "metadatas", "distances"],
        )

        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]

        retrieved: list[RetrievedChunk] = []
        for document, metadata, distance in zip(documents, metadatas, distances):
            if not document:
                continue
            metadata = metadata or {}
            distance_value = float(distance) if distance is not None else 1.0
            score = max(0.0, min(1.0, 1.0 - distance_value))
            retrieved.append(
                RetrievedChunk(
                    index=len(retrieved) + 1,
                    text=str(document),
                    source=str(metadata.get("source", "unknown")),
                    page=metadata.get("page"),
                    chunk_index=int(metadata.get("chunk_index", 0)),
                    score=round(score, 4),
                )
            )
        return retrieved
