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

- `API_KEY` is the app's own secret for the `X-API-Key` header. It is optional for local use: if left empty, the backend starts normally and disables API-key authentication, so leave the sidebar **Backend API key** empty too. Set it to a strong secret before exposing the backend publicly.
- `GEMINI_API_KEY` is **optional on the backend**. It is only used by the backend to call Gemini. If you leave it empty here, enter the key in the Streamlit sidebar **Gemini API key** field instead; the UI forwards it to the backend in the `X-Gemini-API-Key` header.

> Do not use `GEMINI_API_KEY` as the Backend API key. They are separate values.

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

When `API_KEY` is set on the backend, all protected routes require the header `X-API-Key: <API_KEY>`. If `API_KEY` is empty, authentication is disabled and no `X-API-Key` header is needed.

`/ingest`, `/chat`, and `/chat/stream` also need a Gemini API key. The backend uses `GEMINI_API_KEY` from `.env` if it is set; otherwise (or to override it) send the key in the `X-Gemini-API-Key` header. If neither is provided, the backend returns `400` with a clear message. `/stats` does not need a Gemini key.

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

1. In the sidebar, confirm **Backend API URL** = `http://127.0.0.1:8000` (default; override it with `RAGBOT_API_URL` in Streamlit secrets or environment variables).
2. Enter **Backend API key** = the `API_KEY` value from `.env` (leave empty if `API_KEY` is not set on the backend).
3. Enter **Gemini API key** if `GEMINI_API_KEY` is not set on the backend. If it is set on the backend, you can leave this empty.
4. Enter a **Domain** (for example `biology`). Use lowercase letters, numbers, `-`, or `_`.
5. Upload `.txt`, `.md`, or `.pdf` files.
6. Click **Ingest documents** and wait for:
   `Indexed N chunks from X file(s) into 'biology'.`
7. Ask questions in the chat. Use the same domain as the ingested documents.
8. Answers include a **Sources** section showing the retrieved files/pages.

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
- Set `GEMINI_API_KEY`, `API_KEY` (strongly recommended for public deployments), and any other settings as environment variables.

### Streamlit UI on Streamlit Community Cloud

Set these in **App settings → Secrets** (`.streamlit/secrets.toml` locally, already gitignored):

```toml
RAGBOT_API_URL = "https://your-fastapi-backend-url"
RAGBOT_API_KEY = "the API_KEY from the backend"
GEMINI_API_KEY = "your-gemini-api-key"
```

The UI reads `RAGBOT_API_URL`, `RAGBOT_API_KEY`, and `GEMINI_API_KEY` from Streamlit secrets first, then from environment variables. If `RAGBOT_API_URL` is not set, the **Backend API URL** field defaults to `http://127.0.0.1:8000`. `GEMINI_API_KEY` is optional in Streamlit if your FastAPI backend already has it set.

---

## Troubleshooting

- **"I couldn't find relevant information in this domain yet..."**  
  Chroma has no chunks for that domain. Check the sidebar stats, make sure ingestion succeeded, and confirm the question uses the exact same domain as ingestion.

- **`HTTP 401` from the backend**  
  The **Backend API key** in the Streamlit sidebar does not match `API_KEY` in the backend `.env`. Leave both empty only if you intend to disable authentication.

- **`HTTP 400` saying Gemini API key is required**  
  Set `GEMINI_API_KEY` in the backend `.env`, or enter the Gemini API key in the Streamlit sidebar.

- **`HTTP 502` saying the Gemini API key is invalid or not authorized**  
  Check the Gemini API key in the sidebar or backend `.env`. Do not paste the Gemini key into the Backend API key field.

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
