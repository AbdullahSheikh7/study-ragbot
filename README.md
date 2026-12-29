# RAG Bot

A simple, code-focused Retrieval-Augmented Generation (RAG) app for any domain.

- **Backend:** FastAPI + Chroma + Gemini (via the OpenAI Agents SDK and Gemini's OpenAI-compatible endpoint)
- **Frontend:** Streamlit
- **Packaging:** `uv`

Documents are chunked, embedded with Gemini, and stored in Chroma per domain. Questions are answered using only chunks retrieved from the selected domain.

---

## Prerequisites

- Python **3.13+**
- [`uv`](https://docs.astral.sh/uv/) installed
- A Gemini API key from [Google AI Studio](https://aistudio.google.com/)

Install `uv` if you don't have it:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

---

## 1. Install dependencies

From the project root:

```bash
uv sync
```

This creates `.venv` and installs all dependencies, including dev tools.

---

## 2. Configure environment variables

Copy the example file and edit it:

```bash
cp .env.example .env
```

Open `.env` and set at least these two values:

```dotenv
GEMINI_API_KEY=your-gemini-api-key
API_KEY=change-me-to-a-long-random-secret
```

- `GEMINI_API_KEY` is used **only by the backend** to call Gemini.
- `API_KEY` is the app's own secret. Clients (the Streamlit UI or any HTTP client) must send it in the `X-API-Key` header.

> These two values must be different. Do not put `GEMINI_API_KEY` in the Streamlit UI.

Defaults (already in `.env.example`):

```dotenv
GEMINI_MODEL=gemini-2.5-flash-lite
GEMINI_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
EMBEDDING_MODEL=gemini-embedding-001

# Local Chroma by default
CHROMA_URL=
CHROMA_PATH=.chroma
CHROMA_COLLECTION=rag_documents
```

Leave `CHROMA_URL` empty to use local Chroma stored in `.chroma/`.

---

## 3. Run the backend (FastAPI)

From the project root (with `.env` configured):

```bash
uv run fastapi dev main.py
```

The API starts at **http://127.0.0.1:8000** with auto-reload.

Useful URLs:

- Health check: http://127.0.0.1:8000/health
- Interactive docs: http://127.0.0.1:8000/docs

Alternative production-style run:

```bash
uv run fastapi run main.py
```

> Run the backend from the project root so `.env` and `.chroma/` resolve correctly.

### API overview

All protected routes require the header `X-API-Key: <API_KEY>`.

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Health check (no auth) |
| `POST` | `/ingest` | Upload files (`files`, `domain` form fields) and index them |
| `GET` | `/stats?domain=...` | Show indexed chunk/file counts for a domain |
| `POST` | `/chat` | Ask a question, returns full answer + sources |
| `POST` | `/chat/stream` | Ask a question, streams answer tokens via SSE |

Try it with `curl`:

```bash
curl -X POST http://127.0.0.1:8000/ingest \
  -H "X-API-Key: $API_KEY" \
  -F "domain=biology" \
  -F "files=@notes.txt"

curl -X POST http://127.0.0.1:8000/chat \
  -H "X-API-Key: $API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"question":"What is a cell?","domain":"biology"}'
```

---

## 4. Run the frontend (Streamlit)

Keep the backend running in one terminal, then in a second terminal from the project root:

```bash
uv run streamlit run app/ui.py
```

Streamlit opens at **http://localhost:8501**.

### Using the UI

1. In the sidebar, confirm **Backend API URL** is `http://127.0.0.1:8000`.
2. Enter **Backend API key** = the `API_KEY` value from `.env`.
3. Enter a **Domain** (for example `biology`). Use lowercase letters, numbers, `-`, or `_`.
4. Upload `.txt`, `.md`, or `.pdf` files.
5. Click **Ingest documents** and wait for:
   `Indexed N chunks from X file(s) into 'biology'.`
6. Ask questions in the chat. Use the same domain as the ingested documents.
7. Answers include a **Sources** section showing the retrieved files/pages.

The sidebar also shows `Indexed in '<domain>': N chunks from M file(s)` so you can verify that the domain isn't empty.

> Domains are isolated. Documents ingested into `biology` will not be used when asking in `general`.

---

## 5. Run the tests

```bash
uv run pytest -q
```

The tests mock Gemini and Chroma, so no real API key or network access is required.

---

## Deploying Streamlit

Streamlit Cloud hosts **only the UI**. The FastAPI backend must be deployed separately and reachable over the internet.

### Backend

- Deploy FastAPI on a host with persistent storage, or point `CHROMA_URL` at a hosted Chroma server.
- Otherwise `.chroma/` will be lost when the backend restarts or redeploys.
- Set `GEMINI_API_KEY`, `API_KEY`, and any other settings as environment variables.

### Streamlit UI on Streamlit Community Cloud

Set these in **App settings → Secrets** (`.streamlit/secrets.toml` locally, already gitignored):

```toml
RAGBOT_API_URL = "https://your-fastapi-backend-url"
RAGBOT_API_KEY = "the API_KEY from the backend"
```

The UI reads `RAGBOT_API_URL` and `RAGBOT_API_KEY` from Streamlit secrets first, then from environment variables. The default API URL falls back to `http://127.0.0.1:8000`, which only works when Streamlit and FastAPI run on the same machine.

---

## Troubleshooting

- **"I couldn't find relevant information in this domain yet..."**  
  Chroma has no chunks for that domain. Check the sidebar stats, make sure ingestion succeeded, and confirm the question uses the exact same domain as ingestion.

- **`HTTP 401` from the backend**  
  The **Backend API key** in the Streamlit sidebar does not match `API_KEY` in the backend `.env`.

- **Backend unreachable from Streamlit**  
  When deployed, `RAGBOT_API_URL` must be the backend's public URL, not `127.0.0.1`. Both services must be able to talk to each other.

- **Data disappears after deployment**  
  Local Chroma files were wiped (ephemeral filesystem) or requests hit a different backend instance. Use persistent storage or a hosted Chroma via `CHROMA_URL`.

---

## Project structure

```
app/
  api.py       FastAPI routes and app factory
  agent.py     Gemini-backed Agents SDK model and streaming
  config.py    Environment settings
  rag.py       Document parsing, chunking, embeddings, Chroma storage
  schemas.py   Pydantic request/response models
  limits.py    Rate limiting, concurrency, TTL cache
  ui.py        Streamlit frontend
main.py        Exposes the FastAPI `app`
tests/         Pytest suite
```
