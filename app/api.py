import asyncio
import hashlib
import json
import logging
import math
import secrets
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal

from agents import ModelTimeoutError
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, Request, UploadFile
from fastapi.responses import StreamingResponse
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    AuthenticationError,
    RateLimitError,
)
from starlette.background import BackgroundTask

from .agent import RAGAgent
from .config import Settings, get_settings
from .limits import RateLimiter, TTLCache
from .rag import (
    DocumentError,
    EmbeddingClient,
    RagStore,
    RetrievedChunk,
    StoreError,
    build_chunks,
    create_pinecone_index,
)
from .schemas import (
    ChatRequest,
    ChatResponse,
    DomainStatsResponse,
    HealthResponse,
    HistoryMessage,
    IngestResponse,
    SourceInfo,
    normalize_domain,
)

logger = logging.getLogger("ragbot")

NO_CONTEXT_ANSWER = (
    "I couldn't find relevant information in this domain yet. "
    "Upload documents for this domain and try again."
)
EMPTY_ANSWER = "I couldn't generate an answer. Please try rephrasing the question."
SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "X-Accel-Buffering": "no",
}


@dataclass(slots=True)
class Runtime:
    settings: Settings
    store: RagStore
    agent: RAGAgent
    limiter: RateLimiter
    cache: TTLCache[ChatResponse]
    slots: asyncio.Semaphore


@dataclass(frozen=True, slots=True)
class RequestCredential:
    kind: Literal["open", "api_key", "gemini"]
    api_key: str = ""
    gemini_api_key: str | None = None

    @property
    def limit_token(self) -> str:
        if self.kind == "api_key":
            return self.api_key
        return self.gemini_api_key or ""


class SlotLease:
    __slots__ = ("_semaphore", "_released")

    def __init__(self, semaphore: asyncio.Semaphore) -> None:
        self._semaphore = semaphore
        self._released = False

    def release(self) -> None:
        if not self._released:
            self._released = True
            self._semaphore.release()


class RequestGemini:
    __slots__ = ("embedder", "agent", "_client", "_closed")

    def __init__(
        self,
        embedder: Callable[[list[str]], Awaitable[list[list[float]]]] | None,
        agent: RAGAgent,
        client: AsyncOpenAI | None = None,
    ) -> None:
        self.embedder = embedder
        self.agent = agent
        self._client = client
        self._closed = False

    async def aclose(self) -> None:
        if self._client is not None and not self._closed:
            self._closed = True
            await self._client.close()


def _make_gemini_resources(
    settings: Settings, api_key: str
) -> RequestGemini:
    client = AsyncOpenAI(
        api_key=api_key,
        base_url=settings.gemini_base_url,
        timeout=settings.model_timeout_seconds,
    )
    embedder = EmbeddingClient(
        client,
        settings.embedding_model,
        settings.embedding_batch_size,
    )
    agent = RAGAgent(
        client,
        settings.gemini_model,
        settings.model_timeout_seconds,
        settings.max_output_tokens,
    )
    return RequestGemini(embedder.embed, agent, client)


def _request_gemini(
    runtime: Runtime, header_key: str | None
) -> RequestGemini:
    settings = runtime.settings
    requested = (header_key or "").strip()
    env_key = settings.gemini_api_key.strip()
    key = requested or env_key
    if not key:
        raise HTTPException(
            status_code=400,
            detail=(
                "Gemini API key is required. Set GEMINI_API_KEY on the backend "
                "or supply it in the X-Gemini-API-Key header."
            ),
        )
    if key == env_key:
        return RequestGemini(None, runtime.agent)
    return _make_gemini_resources(settings, key)


async def _release_stream_resources(
    lease: SlotLease, resources: RequestGemini
) -> None:
    lease.release()
    await resources.aclose()


def _make_runtime(settings: Settings, store, agent) -> Runtime:
    return Runtime(
        settings=settings,
        store=store,
        agent=agent,
        limiter=RateLimiter(settings.rate_limit_per_minute, max_keys=settings.max_keys),
        cache=TTLCache(settings.cache_max_entries, settings.cache_ttl_seconds),
        slots=asyncio.Semaphore(settings.max_concurrent_requests),
    )


async def _build_runtime(settings: Settings) -> tuple[Runtime, AsyncOpenAI]:
    # Gemini exposes OpenAI-compatible chat and embedding endpoints. The Agents SDK
    # uses this client as transport; no OpenAI key or OpenAI model is involved.
    client = AsyncOpenAI(
        api_key=settings.gemini_api_key.strip() or "unused",
        base_url=settings.gemini_base_url,
        timeout=settings.model_timeout_seconds,
    )
    try:
        embedder = EmbeddingClient(
            client,
            settings.embedding_model,
            settings.embedding_batch_size,
        )
        store = RagStore(
            embedder=embedder.embed,
            index_factory=lambda: create_pinecone_index(settings),
        )
        agent = RAGAgent(
            client,
            settings.gemini_model,
            settings.model_timeout_seconds,
            settings.max_output_tokens,
        )
    except Exception:
        await client.close()
        raise
    return _make_runtime(settings, store, agent), client


def _validate_settings(settings: Settings) -> None:
    if not settings.api_key.strip():
        logger.warning(
            "API_KEY is empty; backend API-key authentication is disabled. "
            "Set API_KEY in .env before exposing the backend publicly."
        )


async def require_api_key(
    request: Request,
    x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
    x_gemini_api_key: Annotated[str | None, Header(alias="X-Gemini-API-Key")] = None,
) -> RequestCredential:
    """Accept a valid backend API key or a caller-supplied Gemini API key.

    A Gemini key only authenticates the request; the provider validates it when
    the key is used for embeddings or answer generation.
    """
    runtime: Runtime = request.app.state.runtime
    expected = runtime.settings.api_key.strip()
    supplied = x_api_key or ""
    gemini_key = (x_gemini_api_key or "").strip() or None
    if not expected:
        return RequestCredential(kind="open", gemini_api_key=gemini_key)
    if supplied and secrets.compare_digest(
        supplied.encode("utf-8"), expected.encode("utf-8")
    ):
        return RequestCredential(
            kind="api_key", api_key=supplied, gemini_api_key=gemini_key
        )
    if gemini_key:
        return RequestCredential(kind="gemini", gemini_api_key=gemini_key)
    raise HTTPException(
        status_code=401,
        detail="Invalid or missing API key.",
        headers={"WWW-Authenticate": "ApiKey"},
    )


def _source_infos(chunks: list[RetrievedChunk]) -> list[SourceInfo]:
    return [
        SourceInfo(
            index=chunk.index,
            source=chunk.source,
            page=chunk.page,
            chunk_index=chunk.chunk_index,
            score=chunk.score,
        )
        for chunk in chunks
    ]


def _effective_gemini_key(
    settings: Settings, credential: RequestCredential
) -> str:
    return (credential.gemini_api_key or settings.gemini_api_key).strip()


def _cache_key(
    settings: Settings, domain: str, question: str, gemini_key: str
) -> str:
    normalized = " ".join(question.lower().split())
    key_digest = hashlib.sha256(gemini_key.encode("utf-8")).hexdigest()
    raw = (
        f"{settings.gemini_model}\0{settings.embedding_model}\0"
        f"{key_digest}\0{domain}\0{normalized}"
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _client_key(
    credential: RequestCredential, payload: ChatRequest, request: Request
) -> str:
    host = request.client.host if request.client else "unknown"
    identity = payload.user_id or host
    key_digest = hashlib.sha256(
        credential.limit_token.encode("utf-8")
    ).hexdigest()[:16]
    return f"{key_digest}:{identity}"


def _preflight(
    runtime: Runtime,
    payload: ChatRequest,
    request: Request,
    credential: RequestCredential,
) -> tuple[list[HistoryMessage], str | None]:
    settings = runtime.settings
    if len(payload.question) > settings.max_question_chars:
        raise HTTPException(
            status_code=422,
            detail=f"Question must be at most {settings.max_question_chars} characters.",
        )

    retry_after = runtime.limiter.hit(_client_key(credential, payload, request))
    if retry_after is not None:
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded. Please wait before trying again.",
            headers={"Retry-After": str(max(1, math.ceil(retry_after)))},
        )

    if settings.max_history_messages > 0:
        history = list(payload.history[-settings.max_history_messages :])
    else:
        history = []
    cache_key = None
    if not history:
        cache_key = _cache_key(
            settings,
            payload.domain,
            payload.question,
            _effective_gemini_key(settings, credential),
        )
    return history, cache_key


def _retry_after_header(exc: RateLimitError, default: int = 5) -> str:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers:
        value = headers.get("retry-after")
        if value:
            try:
                return str(min(max(1, int(float(value))), 60))
            except ValueError:
                pass
    return str(default)


def _to_http_error(
    exc: Exception,
    generic_detail: str = "Failed to generate an answer. Please retry.",
) -> HTTPException:
    if isinstance(exc, HTTPException):
        return exc
    if isinstance(exc, StoreError):
        return HTTPException(status_code=503, detail=str(exc))
    if isinstance(exc, RateLimitError):
        return HTTPException(
            status_code=429,
            detail="The model provider rate limit was reached. Please retry shortly.",
            headers={"Retry-After": _retry_after_header(exc)},
        )
    if isinstance(exc, (APITimeoutError, ModelTimeoutError)):
        return HTTPException(
            status_code=504,
            detail="The model took too long to respond. Please retry.",
        )
    if isinstance(exc, APIConnectionError):
        return HTTPException(
            status_code=502,
            detail="The model service is unreachable. Please retry.",
        )
    if isinstance(exc, AuthenticationError):
        logger.error("Model provider authentication failed", exc_info=exc)
        return HTTPException(
            status_code=502,
            detail="The Gemini API key is invalid or not authorized.",
        )
    if isinstance(exc, APIStatusError):
        logger.warning("Model provider error (status %s): %s", exc.status_code, exc)
        if exc.status_code == 429:
            return HTTPException(
                status_code=429,
                detail="The model provider rate limit was reached. Please retry shortly.",
                headers={"Retry-After": _retry_after_header(exc)},
            )
        return HTTPException(
            status_code=502,
            detail="The model service returned an error. Please retry.",
        )
    logger.error("Request failed", exc_info=(type(exc), exc, exc.__traceback__))
    return HTTPException(
        status_code=502,
        detail=generic_detail,
    )


def _stream_error_detail(exc: Exception) -> str:
    if isinstance(exc, AuthenticationError):
        return "The Gemini API key is invalid or not authorized."
    if isinstance(exc, RateLimitError):
        return "The model provider rate limit was reached. Please retry shortly."
    if isinstance(exc, (APITimeoutError, ModelTimeoutError)):
        return "The model took too long to respond. Please retry."
    if isinstance(exc, APIConnectionError):
        return "The model service is unreachable. Please retry."
    return "Failed to generate an answer. Please retry."


async def _acquire_slot(runtime: Runtime) -> SlotLease:
    try:
        await asyncio.wait_for(
            runtime.slots.acquire(),
            timeout=runtime.settings.queue_timeout_seconds,
        )
    except TimeoutError as exc:
        raise HTTPException(
            status_code=503,
            detail="The server is busy. Please retry shortly.",
            headers={"Retry-After": "1"},
        ) from exc
    return SlotLease(runtime.slots)


def _sse(event: str, data: Any) -> str:
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return f"event: {event}\ndata: {payload}\n\n"


async def _replay_events(response: ChatResponse, cached: bool):
    sources = [source.model_dump(mode="json") for source in response.sources]
    yield _sse("sources", sources)
    if response.answer:
        yield _sse("token", response.answer)
    yield _sse("done", {"cached": cached})


def _sse_response(generator) -> StreamingResponse:
    return StreamingResponse(
        generator,
        media_type="text/event-stream",
        headers=SSE_HEADERS,
    )


async def health(request: Request) -> HealthResponse:
    runtime: Runtime = request.app.state.runtime
    return HealthResponse(
        status="ok",
        index=runtime.settings.pinecone_index_name,
    )


async def ingest(
    request: Request,
    domain: Annotated[str, Form()],
    files: Annotated[list[UploadFile], File()],
    credential: Annotated[RequestCredential, Depends(require_api_key)],
) -> IngestResponse:
    runtime: Runtime = request.app.state.runtime
    settings = runtime.settings
    try:
        normalized_domain = normalize_domain(domain)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not files:
        raise HTTPException(status_code=400, detail="Upload at least one file.")
    if len(files) > settings.max_upload_files:
        raise HTTPException(
            status_code=413,
            detail=f"Upload at most {settings.max_upload_files} files per request.",
        )

    raw_files: list[tuple[str, bytes]] = []
    for upload in files:
        name = upload.filename or ""
        try:
            data = await upload.read(settings.max_file_bytes + 1)
        finally:
            await upload.close()
        if len(data) > settings.max_file_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"'{Path(name).name}' exceeds the {settings.max_file_bytes}-byte limit.",
            )
        if not data:
            raise HTTPException(status_code=400, detail=f"'{Path(name).name}' is empty.")
        raw_files.append((name, data))

    try:
        chunks = await asyncio.to_thread(build_chunks, raw_files, settings)
    except DocumentError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    resources = _request_gemini(runtime, credential.gemini_api_key)
    try:
        if resources.embedder is None:
            indexed = await runtime.store.index_chunks(normalized_domain, chunks)
        else:
            indexed = await runtime.store.index_chunks(
                normalized_domain, chunks, embedder=resources.embedder
            )
    except Exception as exc:
        raise _to_http_error(
            exc,
            generic_detail="Could not index the documents. Check the backend logs and try again.",
        ) from exc
    finally:
        await resources.aclose()

    runtime.cache.clear()
    return IngestResponse(
        domain=normalized_domain,
        files=len(raw_files),
        chunks=indexed,
    )


async def stats(
    request: Request,
    _credential: Annotated[RequestCredential, Depends(require_api_key)],
    domain: str = Query(default="general"),
) -> DomainStatsResponse:
    runtime: Runtime = request.app.state.runtime
    try:
        normalized_domain = normalize_domain(domain)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        chunks, files = await runtime.store.domain_stats(normalized_domain)
    except Exception as exc:
        raise _to_http_error(
            exc,
            generic_detail="Could not read document statistics. Check the backend logs and try again.",
        ) from exc

    return DomainStatsResponse(domain=normalized_domain, chunks=chunks, files=files)


async def chat(
    payload: ChatRequest,
    request: Request,
    credential: Annotated[RequestCredential, Depends(require_api_key)],
) -> ChatResponse:
    runtime: Runtime = request.app.state.runtime
    settings = runtime.settings
    history, cache_key = _preflight(runtime, payload, request, credential)

    if cache_key is not None:
        cached = runtime.cache.get(cache_key)
        if cached is not None:
            return cached.model_copy(update={"cached": True})

    lease = await _acquire_slot(runtime)
    resources: RequestGemini | None = None
    try:
        resources = _request_gemini(runtime, credential.gemini_api_key)
        if resources.embedder is None:
            chunks = await runtime.store.search(payload.domain, payload.question, settings.top_k)
        else:
            chunks = await runtime.store.search(
                payload.domain,
                payload.question,
                settings.top_k,
                embedder=resources.embedder,
            )
        if not chunks:
            return ChatResponse(answer=NO_CONTEXT_ANSWER)

        answer = (
            await resources.agent.answer(
                payload.question,
                chunks,
                history,
                settings.max_history_chars,
            )
        ).strip()
        if not answer:
            answer = EMPTY_ANSWER

        response = ChatResponse(answer=answer, sources=_source_infos(chunks))
        if cache_key is not None and answer != EMPTY_ANSWER:
            runtime.cache.set(cache_key, response)
        return response
    except Exception as exc:
        raise _to_http_error(exc) from exc
    finally:
        if resources is not None:
            await resources.aclose()
        lease.release()


async def chat_stream(
    payload: ChatRequest,
    request: Request,
    credential: Annotated[RequestCredential, Depends(require_api_key)],
) -> StreamingResponse:
    runtime: Runtime = request.app.state.runtime
    settings = runtime.settings
    history, cache_key = _preflight(runtime, payload, request, credential)

    if cache_key is not None:
        cached = runtime.cache.get(cache_key)
        if cached is not None:
            return _sse_response(_replay_events(cached, cached=True))

    lease = await _acquire_slot(runtime)
    resources: RequestGemini | None = None
    try:
        resources = _request_gemini(runtime, credential.gemini_api_key)
        if resources.embedder is None:
            chunks = await runtime.store.search(payload.domain, payload.question, settings.top_k)
        else:
            chunks = await runtime.store.search(
                payload.domain,
                payload.question,
                settings.top_k,
                embedder=resources.embedder,
            )
    except Exception as exc:
        if resources is not None:
            await resources.aclose()
        lease.release()
        raise _to_http_error(exc) from exc

    if not chunks:
        await resources.aclose()
        lease.release()
        response = ChatResponse(answer=NO_CONTEXT_ANSWER)
        return _sse_response(_replay_events(response, cached=False))

    sources = _source_infos(chunks)
    sources_payload = [source.model_dump(mode="json") for source in sources]

    async def events():
        parts: list[str] = []
        try:
            yield _sse("sources", sources_payload)
            async for delta in resources.agent.stream_answer(
                payload.question,
                chunks,
                history,
                settings.max_history_chars,
            ):
                parts.append(delta)
                yield _sse("token", delta)

            answer = "".join(parts).strip()
            if not answer:
                answer = EMPTY_ANSWER
                yield _sse("token", answer)
            if cache_key is not None and answer != EMPTY_ANSWER:
                runtime.cache.set(
                    cache_key,
                    ChatResponse(answer=answer, sources=sources),
                )
            yield _sse("done", {"cached": False})
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.error(
                "Streaming chat failed",
                exc_info=(type(exc), exc, exc.__traceback__),
            )
            yield _sse("error", {"detail": _stream_error_detail(exc)})
        finally:
            await _release_stream_resources(lease, resources)

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers=SSE_HEADERS,
        background=BackgroundTask(_release_stream_resources, lease, resources),
    )


def create_app(settings: Settings | None = None, *, runtime: Runtime | None = None) -> FastAPI:
    resolved = settings or (runtime.settings if runtime is not None else get_settings())

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if runtime is not None:
            app.state.runtime = runtime
            yield
            return

        _validate_settings(resolved)
        built_runtime, client = await _build_runtime(resolved)
        app.state.runtime = built_runtime
        try:
            yield
        finally:
            await client.close()

    application = FastAPI(
        title="ragbot",
        version="0.1.0",
        description="Domain-scoped RAG API with Pinecone, OpenAI Agents SDK and FastAPI.",
        lifespan=lifespan,
    )

    application.add_api_route("/health", health, methods=["GET"], response_model=HealthResponse)
    application.add_api_route(
        "/ingest",
        ingest,
        methods=["POST"],
        response_model=IngestResponse,
    )
    application.add_api_route("/stats", stats, methods=["GET"], response_model=DomainStatsResponse)
    application.add_api_route("/chat", chat, methods=["POST"], response_model=ChatResponse)
    application.add_api_route("/chat/stream", chat_stream, methods=["POST"])
    return application


app = create_app()
