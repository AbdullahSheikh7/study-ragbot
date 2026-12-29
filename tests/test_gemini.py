import json

import httpx
from openai import AsyncOpenAI

from app.agent import RAGAgent
from app.config import Settings
from app.rag import EmbeddingClient, RetrievedChunk

GEMINI_CHAT_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
GEMINI_EMBEDDINGS_URL = "https://generativelanguage.googleapis.com/v1beta/openai/embeddings"


def test_gemini_defaults():
    settings = Settings(_env_file=None)
    assert settings.gemini_model == "gemini-2.5-flash-lite"
    assert settings.embedding_model == "gemini-embedding-001"
    assert settings.gemini_base_url.startswith("https://generativelanguage.googleapis.com/")
    assert "openai_api_key" not in Settings.model_fields


def _completion(model: str, content: str) -> dict:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1_700_000_000,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


def _stream_completion(model: str, parts: list[str]) -> bytes:
    chunks = [
        {
            "id": "chatcmpl-test",
            "object": "chat.completion.chunk",
            "created": 1_700_000_000,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": ""},
                    "finish_reason": None,
                }
            ],
        }
    ]
    for part in parts:
        chunks.append(
            {
                "id": "chatcmpl-test",
                "object": "chat.completion.chunk",
                "created": 1_700_000_000,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": part},
                        "finish_reason": None,
                    }
                ],
            }
        )
    chunks.append(
        {
            "id": "chatcmpl-test",
            "object": "chat.completion.chunk",
            "created": 1_700_000_000,
            "model": model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        }
    )
    body = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
    return (body + "data: [DONE]\n\n").encode()


async def test_agent_calls_gemini_chat_completions_and_streams():
    requests: list[tuple[str, dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append((str(request.url), body))
        if not body.get("stream"):
            return httpx.Response(200, json=_completion(body["model"], "Mock answer [1]"))
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_stream_completion(body["model"], ["Mock ", "stream [1]"]),
        )

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    client = AsyncOpenAI(
        api_key="test-gemini-key",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        http_client=http_client,
    )
    try:
        agent = RAGAgent(client, "gemini-2.5-flash-lite", 30.0, 300)
        chunks = [RetrievedChunk(1, "Cells are the basic unit of life.", "notes.txt", 2, 0, 0.9)]

        answer = await agent.answer("What is a cell?", chunks, [], 1000)
        parts = [part async for part in agent.stream_answer("What is a cell?", chunks, [], 1000)]
    finally:
        await client.close()

    assert answer == "Mock answer [1]"
    assert "".join(parts) == "Mock stream [1]"
    assert len(requests) == 2
    for url, body in requests:
        assert url == GEMINI_CHAT_URL
        assert body["model"] == "gemini-2.5-flash-lite"
        assert "store" not in body
        assert body["messages"][0]["role"] == "system"
        assert "Retrieved context:" in body["messages"][1]["content"]
    assert requests[0][1].get("stream") is None
    assert requests[1][1]["stream"] is True


async def test_embeddings_call_gemini_and_preserve_order():
    requests: list[tuple[str, dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append((str(request.url), body))
        inputs = body["input"]
        data = [
            {"object": "embedding", "index": index, "embedding": [float(index + 1), 0.5]}
            for index in reversed(range(len(inputs)))
        ]
        return httpx.Response(
            200,
            json={
                "object": "list",
                "data": data,
                "model": body["model"],
                "usage": {"prompt_tokens": 4, "total_tokens": 4},
            },
        )

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    client = AsyncOpenAI(
        api_key="test-gemini-key",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        http_client=http_client,
    )
    try:
        embedder = EmbeddingClient(client, "gemini-embedding-001", batch_size=2)
        vectors = await embedder.embed(["one", "two", "three"])
    finally:
        await client.close()

    assert vectors == [[1.0, 0.5], [2.0, 0.5], [1.0, 0.5]]
    assert len(requests) == 2
    for url, body in requests:
        assert url == GEMINI_EMBEDDINGS_URL
        assert body["model"] == "gemini-embedding-001"
        assert body["encoding_format"] == "float"
    assert requests[0][1]["input"] == ["one", "two"]
    assert requests[1][1]["input"] == ["three"]


async def test_embeddings_accept_missing_indices_and_preserve_order():
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        data = [
            {"object": "embedding", "index": None, "embedding": [float(index + 1), 0.5]}
            for index in range(len(body["input"]))
        ]
        return httpx.Response(
            200,
            json={
                "object": "list",
                "data": data,
                "model": body["model"],
                "usage": {"prompt_tokens": 4, "total_tokens": 4},
            },
        )

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    client = AsyncOpenAI(
        api_key="test-gemini-key",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        http_client=http_client,
    )
    try:
        embedder = EmbeddingClient(client, "gemini-embedding-001", batch_size=2)
        vectors = await embedder.embed(["one", "two", "three"])
    finally:
        await client.close()

    assert vectors == [[1.0, 0.5], [2.0, 0.5], [1.0, 0.5]]
