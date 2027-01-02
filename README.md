# RAG Bot

A simple, code-focused Retrieval-Augmented Generation (RAG) app for any domain.

- **Backend:** FastAPI + Pinecone + Gemini (via the OpenAI Agents SDK and Gemini's OpenAI-compatible endpoint)
- **Frontend:** Streamlit
- **Packaging:** `uv`

Documents are chunked, embedded with Gemini, and stored in Pinecone cloud vector database per domain (each domain is a Pinecone namespace). Questions are answered using only chunks retrieved from the selected domain.

---

## Prerequisites

- Python **3.13+**
- [`uv`](https://docs.astral.sh/uv/) installed
- A Gemini API key from [Google AI Studio](https://aistudio.google.com/)
- A Pinecone account and API key (the index is created automatically if missing; see step 2)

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

Open `.env` and set these values:

```dotenv
PINECONE_API_KEY=your-pinecone-api-key
PINECONE_INDEX_NAME=ragbot
GEMINI_API_KEY=your-gemini-api-key
API_KEY=change-me-to-a-long-random-secret
```

- `PINECONE_API_KEY` is the Pinecone API key used by the backend to access Pinecone cloud.
- `PINECONE_INDEX_NAME` is the Pinecone index name (default `ragbot`). On first storage request, the backend checks whether it exists. If not, it automatically creates a **serverless cosine index** with:
  - **Dimension:** `EMBEDDING_DIMENSION` (default `3072`, matching `gemini-embedding-001`)
  - **Cloud/region:** `PINECONE_CLOUD` (default `aws`) and `PINECONE_REGION` (default `us-east-1`)
  - If the index already exists, it is reused as-is. Make sure an existing index has the right dimension and cosine metric.
- `API_KEY` is the app's own secret for the `X-API-Key` header. It is optional for local use: if left empty, the backend starts normally and disables API-key authentication, so leave the sidebar **Backend API key** empty too. Set it to a strong secret before exposing the backend publicly. Protected routes also accept a caller-supplied Gemini key in `X-Gemini-API-Key` as an alternative credential, so users with their own Gemini key do not need the backend API key.
- `GEMINI_API_KEY` is **optional on the backend**. It is only used by the backend to call Gemini. If you leave it empty here, enter the key in the Streamlit sidebar **Gemini API key** field instead; the UI forwards it to the backend in the `X-Gemini-API-Key` header.

> Do not use `GEMINI_API_KEY` as the Backend API key. They are separate values.

Defaults (already in `.env.example`):

```dotenv
GEMINI_MODEL=gemini-2.5-flash-lite
GEMINI_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
EMBEDDING_MODEL=gemini-embedding-001

PINECONE_API_KEY=
PINECONE_INDEX_NAME=ragbot
PINECONE_CLOUD=aws
PINECONE_REGION=us-east-1
EMBEDDING_DIMENSION=3072
```

Pinecone is always used as a cloud service; there is no local database fallback. If `PINECONE_API_KEY` is empty, the server still starts, and storage endpoints return a clear `503` error until the key is configured.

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

> Run the backend from the project root so `.env` resolves correctly.

### API overview

When `API_KEY` is set on the backend, protected routes accept **either**:

- `X-API-Key: <API_KEY>` — the backend API key, or
- `X-Gemini-API-Key: <GEMINI_KEY>` — a user-supplied Gemini key.

If `API_KEY` is empty, authentication is disabled and no credential header is needed. When a Gemini key is supplied in `X-Gemini-API-Key`, it is used for that request's embeddings and answer generation even when `GEMINI_API_KEY` is configured on the backend; no backend API key is required.

`/ingest`, `/chat`, and `/chat/stream` need a Gemini API key from either the request header or `GEMINI_API_KEY` in `.env`. If neither is provided, the backend returns `400` with a clear message. `/stats` does not call Gemini, but accepts the same alternative headers as the other protected routes. The answer cache and rate-limit buckets are kept separate per Gemini key.

Supported upload formats: `.txt`, `.md`, `.markdown`, `.pdf`, `.doc`, `.docx`, `.ppt`, `.pptx`. Office documents are parsed with pure-Python extractors (no LibreOffice required); slide numbers are stored as page metadata, while Word documents use no page number.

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
5. Upload `.txt`, `.md`, `.markdown`, `.pdf`, `.doc`, `.docx`, `.ppt`, or `.pptx` files.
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

The tests mock Gemini and use an in-memory fake Pinecone index, so no real API keys or network access are required.

---

## Deploying Streamlit

Streamlit Cloud hosts **only the UI**. The FastAPI backend must be deployed separately and reachable over the internet.

### Backend

- Set `PINECONE_API_KEY`, `PINECONE_INDEX_NAME`, `GEMINI_API_KEY`, `API_KEY` (strongly recommended for public deployments), and any other settings as environment variables.
- Because Pinecone is hosted cloud storage, data persists across backend restarts and multiple backend replicas.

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
  Pinecone has no chunks in that namespace/domain. Check the sidebar stats, make sure ingestion succeeded, and confirm the question uses the exact same domain as ingestion.

- **`HTTP 503` saying Pinecone is not configured or the index could not be opened/created**  
  Check `PINECONE_API_KEY`, `PINECONE_INDEX_NAME`, `PINECONE_CLOUD`, `PINECONE_REGION`, and `EMBEDDING_DIMENSION` in the backend `.env`. The backend creates a missing index automatically; if creation fails, check your Pinecone plan/region and API key permissions. An existing index must have dimension `3072` with metric `cosine`.

- **`HTTP 401` from the backend**  
  Send either the **Backend API key** matching `API_KEY` in the backend `.env` or a non-empty Gemini key in `X-Gemini-API-Key`. Leave both empty only if you intend to disable authentication.

- **`HTTP 400` saying Gemini API key is required**  
  Set `GEMINI_API_KEY` in the backend `.env`, or enter the Gemini API key in the Streamlit sidebar.

- **`HTTP 502` saying the Gemini API key is invalid or not authorized**  
  Check the Gemini API key in the sidebar or backend `.env`. Do not paste the Gemini key into the Backend API key field.

- **Backend unreachable from Streamlit**  
  When deployed, `RAGBOT_API_URL` must be the backend's public URL, not `127.0.0.1`. Both services must be able to talk to each other.

- **Data disappears after deployment**  
  Verify all backend instances use the same Pinecone index and domain/namespace. Also check you are not accidentally pointing at a different `PINECONE_INDEX_NAME`.

---

## Project structure

```
app/
  api.py       FastAPI routes and app factory
  agent.py     Gemini-backed Agents SDK model and streaming
  config.py    Environment settings
  rag.py       Document parsing, chunking, embeddings, Pinecone storage
  office.py    DOCX/DOC/PPTX/PPT text extraction
  schemas.py   Pydantic request/response models
  limits.py    Rate limiting, concurrency, TTL cache
  ui.py        Streamlit frontend
main.py        Exposes the FastAPI `app`
tests/         Pytest suite
```
