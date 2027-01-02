import json

from fastapi.testclient import TestClient

from app.api import NO_CONTEXT_ANSWER, _make_runtime, create_app
from app.config import Settings
from app.rag import RetrievedChunk

AUTH = {"X-API-Key": "test-secret"}


def make_settings(**overrides) -> Settings:
    values = {
        "gemini_api_key": "test-gemini-key",
        "api_key": "test-secret",
        "rate_limit_per_minute": 100,
        "max_upload_files": 2,
        "max_file_bytes": 10_000,
        "chunk_size": 100,
        "chunk_overlap": 20,
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)


class FakeStore:
    def __init__(self, chunks: list[RetrievedChunk] | None = None) -> None:
        self.chunks = chunks or []
        self.search_calls: list[tuple[str, str, int]] = []
        self.indexed: tuple[str, list] | None = None

    async def search(
        self, domain: str, query: str, top_k: int, embedder=None
    ) -> list[RetrievedChunk]:
        self.search_calls.append((domain, query, top_k))
        self.last_embedder = embedder
        return self.chunks[:top_k]

    async def index_chunks(self, domain: str, chunks: list, embedder=None) -> int:
        self.indexed = (domain, chunks)
        self.last_embedder = embedder
        return len(chunks)

    async def domain_stats(self, domain: str) -> tuple[int, int]:
        return 3, 2


class FakeAgent:
    def __init__(self, fail_stream: bool = False) -> None:
        self.calls = 0
        self.stream_calls = 0
        self.fail_stream = fail_stream

    async def answer(self, question, chunks, history, max_history_chars) -> str:
        self.calls += 1
        return f"Answer about {question} [1]"

    async def stream_answer(self, question, chunks, history, max_history_chars):
        self.stream_calls += 1
        if self.fail_stream:
            yield "partial "
            raise RuntimeError("boom")
        for part in ("Streamed ", "answer [1]"):
            yield part


def make_client(chunks=None, agent=None, **setting_overrides):
    settings = make_settings(**setting_overrides)
    store = FakeStore(chunks)
    agent = agent or FakeAgent()
    runtime = _make_runtime(settings, store, agent)
    app = create_app(settings, runtime=runtime)
    return TestClient(app), runtime, store, agent


def sample_chunks() -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            index=1,
            text="Cells are the basic unit of life.",
            source="notes.txt",
            page=2,
            chunk_index=0,
            score=0.91,
        )
    ]


def parse_sse(body: str) -> list[tuple[str, object]]:
    events: list[tuple[str, object]] = []
    for block in body.strip().split("\n\n"):
        name = "message"
        data: object = None
        for line in block.splitlines():
            if line.startswith("event:"):
                name = line[6:].strip()
            elif line.startswith("data:"):
                data = json.loads(line[5:].strip())
        if data is not None:
            events.append((name, data))
    return events


def test_health_and_auth():
    client, _, _, _ = make_client()
    with client:
        assert client.get("/health").json() == {
            "status": "ok",
            "index": "ragbot",
        }
        payload = {"question": "What is a cell?", "domain": "biology"}
        assert client.post("/chat", json=payload).status_code == 401
        assert client.post("/chat", json=payload, headers={"X-API-Key": "wrong"}).status_code == 401
        assert client.post("/chat", json=payload, headers=AUTH).status_code == 200


def test_chat_returns_sources_and_uses_cache_for_single_turn():
    client, _, store, agent = make_client(chunks=sample_chunks())
    payload = {"question": "What is a cell?", "domain": "biology", "user_id": "u1"}
    with client:
        first = client.post("/chat", json=payload, headers=AUTH)
        assert first.status_code == 200
        data = first.json()
        assert data["answer"] == "Answer about What is a cell? [1]"
        assert data["cached"] is False
        assert data["sources"] == [
            {
                "index": 1,
                "source": "notes.txt",
                "page": 2,
                "chunk_index": 0,
                "score": 0.91,
            }
        ]

        second = client.post("/chat", json=payload, headers=AUTH).json()
        assert second["cached"] is True
        assert second["answer"] == data["answer"]
        assert agent.calls == 1
        assert len(store.search_calls) == 1

        with_history = {**payload, "history": [{"role": "user", "content": "Earlier question"}]}
        third = client.post("/chat", json=with_history, headers=AUTH).json()
        assert third["cached"] is False
        assert agent.calls == 2
        assert len(store.search_calls) == 2


def test_chat_without_documents_skips_agent():
    client, _, _, agent = make_client(chunks=[])
    with client:
        response = client.post(
            "/chat",
            json={"question": "What is a cell?", "domain": "biology"},
            headers=AUTH,
        )
        assert response.status_code == 200
        assert response.json() == {
            "answer": NO_CONTEXT_ANSWER,
            "sources": [],
            "cached": False,
        }
        assert agent.calls == 0


def test_chat_validates_request_fields():
    client, _, _, _ = make_client(chunks=sample_chunks())
    with client:
        assert client.post(
            "/chat",
            json={"question": "x", "domain": "Bad Domain!"},
            headers=AUTH,
        ).status_code == 422
        assert client.post(
            "/chat",
            json={"question": "   ", "domain": "biology"},
            headers=AUTH,
        ).status_code == 422
        assert client.post(
            "/chat",
            json={
                "question": "x",
                "domain": "biology",
                "history": [{"role": "system", "content": "nope"}],
            },
            headers=AUTH,
        ).status_code == 422


def test_chat_stream_emits_tokens_sources_and_done_then_replays_cache():
    client, _, _, agent = make_client(chunks=sample_chunks())
    payload = {"question": "What is a cell?", "domain": "biology"}
    with client:
        first = client.post("/chat/stream", json=payload, headers=AUTH)
        assert first.status_code == 200
        assert first.headers["content-type"].startswith("text/event-stream")
        events = parse_sse(first.text)
        assert [name for name, _ in events] == ["sources", "token", "token", "done"]
        tokens = "".join(data for name, data in events if name == "token")
        assert tokens == "Streamed answer [1]"
        assert events[0][1][0]["source"] == "notes.txt"
        assert events[-1][1]["cached"] is False
        assert agent.stream_calls == 1

        second = client.post("/chat/stream", json=payload, headers=AUTH)
        cached_events = parse_sse(second.text)
        cached_tokens = "".join(data for name, data in cached_events if name == "token")
        assert cached_tokens == "Streamed answer [1]"
        assert cached_events[-1] == ("done", {"cached": True})
        assert agent.stream_calls == 1


def test_chat_stream_reports_midstream_error():
    client, _, _, _ = make_client(chunks=sample_chunks(), agent=FakeAgent(fail_stream=True))
    with client:
        response = client.post(
            "/chat/stream",
            json={"question": "What is a cell?", "domain": "biology"},
            headers=AUTH,
        )
        assert response.status_code == 200
        events = parse_sse(response.text)
        assert [name for name, _ in events] == ["sources", "token", "error"]
        assert events[-1][1]["detail"] == "Failed to generate an answer. Please retry."


def test_rate_limit_is_per_user_and_applies_to_cache_hits():
    client, _, _, agent = make_client(chunks=sample_chunks(), rate_limit_per_minute=1)
    with client:
        first = client.post(
            "/chat",
            json={"question": "What is a cell?", "domain": "biology", "user_id": "u1"},
            headers=AUTH,
        )
        assert first.status_code == 200

        blocked = client.post(
            "/chat",
            json={"question": "What is a cell?", "domain": "biology", "user_id": "u1"},
            headers=AUTH,
        )
        assert blocked.status_code == 429
        assert int(blocked.headers["Retry-After"]) >= 1

        other_user = client.post(
            "/chat",
            json={"question": "What is a cell?", "domain": "biology", "user_id": "u2"},
            headers=AUTH,
        )
        assert other_user.status_code == 200
        assert other_user.json()["cached"] is True
        assert agent.calls == 1


def test_ingest_documents_validates_and_clears_cache():
    client, _, store, agent = make_client(chunks=sample_chunks())
    with client:
        payload = {"question": "What is a cell?", "domain": "biology", "user_id": "u1"}
        assert client.post("/chat", json=payload, headers=AUTH).status_code == 200
        assert client.post("/chat", json=payload, headers=AUTH).json()["cached"] is True
        assert agent.calls == 1

        response = client.post(
            "/ingest",
            headers=AUTH,
            data={"domain": "Biology"},
            files=[("files", ("notes.txt", b"Cells are the basic unit of life. " * 20, "text/plain"))],
        )
        assert response.status_code == 200
        body = response.json()
        assert body["domain"] == "biology"
        assert body["files"] == 1
        assert body["chunks"] == len(store.indexed[1])
        assert body["chunks"] > 1

        after_ingest = client.post("/chat", json=payload, headers=AUTH).json()
        assert after_ingest["cached"] is False
        assert agent.calls == 2


def test_ingest_rejects_invalid_requests():
    client, _, _, _ = make_client(max_upload_files=1)
    with client:
        assert client.post(
            "/ingest",
            headers=AUTH,
            data={"domain": "Bad Domain!"},
            files=[("files", ("notes.txt", b"hello", "text/plain"))],
        ).status_code == 400

        too_many = client.post(
            "/ingest",
            headers=AUTH,
            data={"domain": "biology"},
            files=[
                ("files", ("a.txt", b"hello", "text/plain")),
                ("files", ("b.txt", b"world", "text/plain")),
            ],
        )
        assert too_many.status_code == 413

        bad_type = client.post(
            "/ingest",
            headers=AUTH,
            data={"domain": "biology"},
            files=[("files", ("script.exe", b"hello", "application/octet-stream"))],
        )
        assert bad_type.status_code == 400
        assert "Unsupported file type" in bad_type.json()["detail"]

        too_large = client.post(
            "/ingest",
            headers=AUTH,
            data={"domain": "biology"},
            files=[("files", ("big.txt", b"x" * 10_001, "text/plain"))],
        )
        assert too_large.status_code == 413


def test_stats_requires_auth_and_reports_counts():
    client, _, _, _ = make_client()
    with client:
        assert client.get("/stats", params={"domain": "biology"}).status_code == 401
        response = client.get("/stats", params={"domain": "biology"}, headers=AUTH)
        assert response.status_code == 200
        assert response.json() == {"domain": "biology", "chunks": 3, "files": 2}
        assert (
            client.get("/stats", params={"domain": "Bad Domain!"}, headers=AUTH).status_code
            == 400
        )


def test_gemini_key_can_come_from_request_header(monkeypatch):
    import app.api as api_module

    async def fake_embedder(texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr(
        api_module,
        "_make_gemini_resources",
        lambda settings, api_key: api_module.RequestGemini(
            fake_embedder, FakeAgent()
        ),
    )
    client, _, store, _ = make_client(chunks=sample_chunks(), gemini_api_key="")
    with client:
        missing_key = client.post(
            "/chat",
            json={"question": "What is a cell?", "domain": "biology"},
            headers=AUTH,
        )
        assert missing_key.status_code == 400
        assert "Gemini API key" in missing_key.json()["detail"]

        response = client.post(
            "/chat",
            json={"question": "What is a cell?", "domain": "biology"},
            headers={**AUTH, "X-Gemini-API-Key": "browser-key"},
        )
        assert response.status_code == 200
        assert response.json()["sources"][0]["source"] == "notes.txt"
        assert store.last_embedder is fake_embedder


def test_ingest_requires_gemini_key_when_missing_everywhere():
    client, _, _, _ = make_client(gemini_api_key="")
    with client:
        response = client.post(
            "/ingest",
            headers=AUTH,
            data={"domain": "biology"},
            files=[("files", ("notes.txt", b"Cells are the basic unit of life.", "text/plain"))],
        )
        assert response.status_code == 400
        assert "Gemini API key" in response.json()["detail"]


def test_empty_api_key_disables_auth_and_allows_keyless_requests():
    client, _, store, agent = make_client(chunks=sample_chunks(), api_key="")
    with client:
        assert client.get("/health").status_code == 200
        stats = client.get("/stats", params={"domain": "biology"})
        assert stats.status_code == 200
        chat = client.post(
            "/chat",
            json={"question": "What is a cell?", "domain": "biology"},
        )
        assert chat.status_code == 200
        assert agent.calls == 1
        ingest = client.post(
            "/ingest",
            data={"domain": "biology"},
            files=[("files", ("notes.txt", b"Cells are the basic unit of life.", "text/plain"))],
        )
        assert ingest.status_code == 200


def test_app_starts_without_pinecone_key_and_reports_configuration_error():
    settings = make_settings(
        api_key="", gemini_api_key="", pinecone_api_key=""
    )
    app = create_app(settings)
    with TestClient(app) as client:
        assert client.get("/health").json() == {"status": "ok", "index": "ragbot"}
        response = client.get("/stats", params={"domain": "biology"})
        assert response.status_code == 503
        assert "PINECONE_API_KEY" in response.json()["detail"]


def _install_fake_gemini(monkeypatch):
    import app.api as api_module

    created_keys: list[str] = []

    async def fake_embedder(texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]

    def fake_make(settings, api_key):
        created_keys.append(api_key)
        return api_module.RequestGemini(fake_embedder, FakeAgent())

    monkeypatch.setattr(api_module, "_make_gemini_resources", fake_make)
    return created_keys, fake_embedder


def test_gemini_key_alone_authorizes_protected_routes(monkeypatch):
    created_keys, fake_embedder = _install_fake_gemini(monkeypatch)
    client, _, store, env_agent = make_client(chunks=sample_chunks())
    browser_headers = {"X-Gemini-API-Key": "browser-key"}

    with client:
        chat = client.post(
            "/chat",
            json={"question": "How do cells store energy?", "domain": "biology"},
            headers=browser_headers,
        )
        assert chat.status_code == 200
        assert chat.json()["answer"] == "Answer about How do cells store energy? [1]"
        assert store.last_embedder is fake_embedder

        stream = client.post(
            "/chat/stream",
            json={"question": "What do chloroplasts do?", "domain": "biology"},
            headers=browser_headers,
        )
        assert stream.status_code == 200
        events = parse_sse(stream.text)
        tokens = "".join(data for name, data in events if name == "token")
        assert tokens == "Streamed answer [1]"

        ingest = client.post(
            "/ingest",
            headers=browser_headers,
            data={"domain": "biology"},
            files=[("files", ("notes.txt", b"Cells store energy.", "text/plain"))],
        )
        assert ingest.status_code == 200
        assert store.last_embedder is fake_embedder

        stats = client.get(
            "/stats", params={"domain": "biology"}, headers=browser_headers
        )
        assert stats.status_code == 200
        assert stats.json() == {"domain": "biology", "chunks": 3, "files": 2}

    assert created_keys == ["browser-key", "browser-key", "browser-key"]
    assert env_agent.calls == 0
    assert env_agent.stream_calls == 0


def test_gemini_keys_do_not_share_cache_with_each_other_or_backend_key(monkeypatch):
    created_keys, _ = _install_fake_gemini(monkeypatch)
    client, _, _, env_agent = make_client(chunks=sample_chunks())
    payload = {"question": "What is a cell?", "domain": "biology"}

    with client:
        first = client.post("/chat", json=payload, headers=AUTH)
        assert first.status_code == 200
        assert first.json()["cached"] is False
        assert env_agent.calls == 1

        backend_cached = client.post("/chat", json=payload, headers=AUTH)
        assert backend_cached.json()["cached"] is True
        assert env_agent.calls == 1

        browser = client.post(
            "/chat",
            json=payload,
            headers={"X-Gemini-API-Key": "browser-key"},
        )
        assert browser.status_code == 200
        assert browser.json()["cached"] is False
        assert created_keys == ["browser-key"]
        assert env_agent.calls == 1

        browser_cached = client.post(
            "/chat",
            json=payload,
            headers={"X-Gemini-API-Key": "browser-key"},
        )
        assert browser_cached.json()["cached"] is True
        assert created_keys == ["browser-key"]

        other = client.post(
            "/chat",
            json=payload,
            headers={"X-Gemini-API-Key": "other-browser-key"},
        )
        assert other.json()["cached"] is False
        assert created_keys == ["browser-key", "other-browser-key"]


def test_blank_gemini_header_does_not_bypass_api_key():
    client, _, _, _ = make_client(chunks=sample_chunks())
    payload = {"question": "What is a cell?", "domain": "biology"}
    with client:
        assert (
            client.post(
                "/chat", json=payload, headers={"X-Gemini-API-Key": "   "}
            ).status_code
            == 401
        )
        assert (
            client.get(
                "/stats",
                params={"domain": "biology"},
                headers={"X-Gemini-API-Key": "\t"},
            ).status_code
            == 401
        )
