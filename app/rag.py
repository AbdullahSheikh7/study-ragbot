import asyncio
import hashlib
import io
import re
import threading
from collections import defaultdict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path

from openai import AsyncOpenAI
from pinecone import Pinecone, ServerlessSpec
from pinecone.errors import NotFoundError
from pypdf import PdfReader

from .config import Settings
from .office import OFFICE_EXTENSIONS, OfficeExtractionError, extract_office_pages

SUPPORTED_EXTENSIONS = {".txt", ".md", ".markdown", ".pdf"} | set(OFFICE_EXTENSIONS)
_WHITESPACE_RE = re.compile(r"[ \t]+")
_MANY_NEWLINES_RE = re.compile(r"\n{3,}")


class DocumentError(ValueError):
    pass


class StoreError(RuntimeError):
    pass


def _is_namespace_not_found(exc: Exception) -> bool:
    return isinstance(exc, NotFoundError) and "namespace" in str(exc).lower()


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


def create_pinecone_index(settings: Settings):
    api_key = settings.pinecone_api_key.strip()
    if not api_key:
        raise StoreError(
            "Pinecone is not configured. Set PINECONE_API_KEY in the backend .env."
        )
    index_name = settings.pinecone_index_name.strip()
    try:
        pc = Pinecone(api_key=api_key)
        if not pc.has_index(index_name):
            try:
                pc.create_index(
                    name=index_name,
                    dimension=settings.embedding_dimension,
                    metric="cosine",
                    spec=ServerlessSpec(
                        cloud=settings.pinecone_cloud,
                        region=settings.pinecone_region,
                    ),
                    timeout=60,
                )
            except Exception as create_exc:
                # Another worker may have created it concurrently.
                if not pc.has_index(index_name):
                    raise StoreError(
                        f"Could not create Pinecone index '{index_name}': {create_exc}"
                    ) from create_exc
        return pc.index(name=index_name)
    except StoreError:
        raise
    except Exception as exc:
        raise StoreError(
            f"Could not open Pinecone index '{index_name}': {exc}"
        ) from exc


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
            "Upload .txt, .md, .markdown, .pdf, .doc, .docx, .ppt or .pptx files."
        )

    if suffix in OFFICE_EXTENSIONS:
        try:
            pages = extract_office_pages(
                source, data, max_file_size=settings.max_file_bytes
            )
        except OfficeExtractionError as exc:
            raise DocumentError(str(exc)) from exc
    elif suffix == ".pdf":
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
        index=None,
        embedder: Callable[[list[str]], Awaitable[list[list[float]]]] | None = None,
        *,
        index_factory: Callable[[], object] | None = None,
    ) -> None:
        self.index = index
        self._index_factory = index_factory
        self._index_lock = threading.Lock()
        self.embedder = embedder

    def _get_index(self):
        if self.index is not None:
            return self.index
        with self._index_lock:
            if self.index is not None:
                return self.index
            if self._index_factory is None:
                raise StoreError(
                    "Pinecone is not configured. Set PINECONE_API_KEY in the backend .env."
                )
            try:
                self.index = self._index_factory()
            except StoreError:
                raise
            except Exception as exc:
                raise StoreError(f"Could not open Pinecone index: {exc}") from exc
            return self.index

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
        active_embedder = embedder or self.embedder
        if active_embedder is None:
            raise RuntimeError("No embedding provider configured")
        embeddings = await active_embedder([c.text for c in chunks])
        vectors = [
            {
                "id": chunk_id,
                "values": embedding,
                "metadata": {
                    "text": c.text,
                    "source": c.source,
                    "chunk_index": c.chunk_index,
                    **({"page": c.page} if c.page is not None else {}),
                },
            }
            for chunk_id, embedding, c in zip(ids, embeddings, chunks)
        ]

        def write() -> None:
            index = self._get_index()
            try:
                try:
                    index.delete(
                        filter={"source": {"$eq": source}},
                        namespace=domain,
                    )
                except NotFoundError as exc:
                    # Pinecone raises 404 when deleting from a namespace that
                    # does not exist yet; the following upsert creates it.
                    if not _is_namespace_not_found(exc):
                        raise
                for start in range(0, len(vectors), 100):
                    index.upsert(
                        vectors=vectors[start : start + 100],
                        namespace=domain,
                    )
            except StoreError:
                raise
            except Exception as exc:
                raise StoreError(f"Pinecone upsert failed: {exc}") from exc

        await asyncio.to_thread(write)
        return len(ids)

    async def domain_stats(self, domain: str) -> tuple[int, int]:
        def read_stats() -> tuple[int, int]:
            index = self._get_index()
            try:
                chunk_count = 0
                sources: set[str] = set()
                for page in index.list(namespace=domain, limit=100):
                    ids = [item.id for item in page.vectors]
                    if not ids:
                        continue
                    chunk_count += len(ids)
                    fetched = index.fetch(ids=ids, namespace=domain)
                    for vector in fetched.vectors.values():
                        metadata = getattr(vector, "metadata", None) or {}
                        if metadata.get("source"):
                            sources.add(str(metadata["source"]))
                return chunk_count, len(sources)
            except NotFoundError as exc:
                if _is_namespace_not_found(exc):
                    return 0, 0
                raise StoreError(f"Pinecone stats request failed: {exc}") from exc
            except StoreError:
                raise
            except Exception as exc:
                raise StoreError(f"Pinecone stats request failed: {exc}") from exc

        return await asyncio.to_thread(read_stats)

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

        def query_index():
            index = self._get_index()
            try:
                return index.query(
                    vector=query_vector,
                    top_k=top_k,
                    namespace=domain,
                    include_metadata=True,
                )
            except NotFoundError as exc:
                if _is_namespace_not_found(exc):
                    return None
                raise StoreError(f"Pinecone search failed: {exc}") from exc
            except StoreError:
                raise
            except Exception as exc:
                raise StoreError(f"Pinecone search failed: {exc}") from exc

        result = await asyncio.to_thread(query_index)
        if result is None:
            return []
        retrieved: list[RetrievedChunk] = []
        for match in result.matches or []:
            metadata = getattr(match, "metadata", None) or {}
            text = metadata.get("text")
            if not text:
                continue
            page = metadata.get("page")
            score = max(0.0, min(1.0, float(getattr(match, "score", 0.0) or 0.0)))
            retrieved.append(
                RetrievedChunk(
                    index=len(retrieved) + 1,
                    text=str(text),
                    source=str(metadata.get("source", "unknown")),
                    page=int(page) if page is not None else None,
                    chunk_index=int(metadata.get("chunk_index", 0)),
                    score=round(score, 4),
                )
            )
        return retrieved
