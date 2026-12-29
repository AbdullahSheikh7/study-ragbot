import json
import os
import re
import uuid

import httpx
import streamlit as st

DOMAIN_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")

st.set_page_config(page_title="RAG Bot", page_icon=":books:", layout="wide")


def _reset_chat() -> None:
    st.session_state.messages = []


def _error_text(response: httpx.Response) -> str:
    try:
        detail = response.json().get("detail", response.text)
    except (ValueError, AttributeError):
        detail = response.text
    if isinstance(detail, list):
        parts = []
        for item in detail:
            if isinstance(item, dict):
                location = ".".join(str(piece) for piece in item.get("loc", []))
                message = str(item.get("msg", item))
                parts.append(f"{location}: {message}" if location else message)
            else:
                parts.append(str(item))
        detail = "; ".join(parts)
    return f"HTTP {response.status_code}: {detail}"


def _render_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander("Sources"):
        for source in sources:
            page = source.get("page")
            location = f"{source.get('source', 'unknown')}"
            if page is not None:
                location += f" (page {page})"
            score = source.get("score")
            score_text = f" - similarity {float(score):.2f}" if score is not None else ""
            st.markdown(f"**[{source.get('index')}]** `{location}`{score_text}")


if "messages" not in st.session_state:
    st.session_state.messages = []
if "client_id" not in st.session_state:
    st.session_state.client_id = uuid.uuid4().hex
if "domain" not in st.session_state:
    st.session_state.domain = os.getenv("RAGBOT_DOMAIN", "general")

def _config_value(name: str, default: str = "") -> str:
    try:
        value = st.secrets.get(name)
    except Exception:
        value = None
    if value is None or value == "":
        value = os.getenv(name, default)
    return str(value)


def _request_headers(api_key: str, gemini_api_key: str) -> dict[str, str]:
    headers: dict[str, str] = {}
    if api_key:
        headers["X-API-Key"] = api_key
    if gemini_api_key:
        headers["X-Gemini-API-Key"] = gemini_api_key
    return headers


def _render_domain_stats(api_url: str, api_key: str, domain: str, domain_valid: bool) -> None:
    if not api_url or not domain_valid:
        return
    try:
        response = httpx.get(
            f"{api_url}/stats",
            params={"domain": domain},
            headers=_request_headers(api_key, ""),
            timeout=httpx.Timeout(10.0, connect=5.0),
        )
    except httpx.HTTPError:
        return
    if response.status_code == 401:
        st.sidebar.warning(
            "Backend rejected the API key. Use API_KEY from the backend .env."
        )
        return
    if not response.is_success:
        return
    result = response.json()
    chunks = int(result["chunks"])
    files = int(result["files"])
    if chunks == 0:
        st.sidebar.warning(
            f"No documents indexed for '{result['domain']}' yet. "
            "Upload files and click 'Ingest documents'."
        )
    else:
        st.sidebar.caption(
            f"Indexed in '{result['domain']}': {chunks} chunks from {files} file(s)"
        )


st.title("RAG Bot")
st.caption("Upload documents for a domain, then ask questions grounded in those documents.")

st.sidebar.markdown("### Backend API")
st.sidebar.caption(
    "Start the FastAPI backend first (`uv run fastapi dev main.py`). "
    "Set its URL and API key below, or via `RAGBOT_API_URL` / `RAGBOT_API_KEY` "
    "in Streamlit secrets or environment variables."
)

api_url = st.sidebar.text_input(
    "Backend API URL",
    value=_config_value("RAGBOT_API_URL", "http://127.0.0.1:8000"),
    help="URL of the running FastAPI backend, e.g. http://127.0.0.1:8000",
).rstrip("/")
api_key = st.sidebar.text_input(
    "Backend API key",
    value=_config_value("RAGBOT_API_KEY"),
    type="password",
    help=(
        "Must match API_KEY in the backend .env (not GEMINI_API_KEY). "
        "Leave empty if the backend has no API_KEY set."
    ),
)
gemini_api_key = st.sidebar.text_input(
    "Gemini API key",
    value=_config_value("GEMINI_API_KEY"),
    type="password",
    help=(
        "Used by the backend for embeddings and answers. Optional if "
        "GEMINI_API_KEY is set on the backend."
    ),
)
if not api_url:
    st.sidebar.info("Enter the Backend API URL to connect to the backend.")
domain = st.sidebar.text_input(
    "Domain",
    key="domain",
    on_change=_reset_chat,
).strip().lower()
domain_valid = bool(DOMAIN_RE.fullmatch(domain))
if not domain_valid:
    st.sidebar.error("Use 1-64 lowercase letters, numbers, '-' or '_'.")

uploaded_files = st.sidebar.file_uploader(
    "Documents",
    type=["txt", "md", "markdown", "pdf"],
    accept_multiple_files=True,
    help="UTF-8 text/markdown or PDF. Changing the domain clears this chat.",
)

ingest_clicked = st.sidebar.button(
    "Ingest documents",
    disabled=not uploaded_files or not api_url or not domain_valid,
    width="stretch",
)

if ingest_clicked and uploaded_files:
    files = [
        ("files", (uploaded.name, uploaded.getvalue(), uploaded.type or "application/octet-stream"))
        for uploaded in uploaded_files
    ]
    try:
        response = httpx.post(
            f"{api_url}/ingest",
            headers=_request_headers(api_key, gemini_api_key),
            data={"domain": domain},
            files=files,
            timeout=httpx.Timeout(120.0, connect=10.0),
        )
        if response.is_success:
            result = response.json()
            st.sidebar.success(
                f"Indexed {result['chunks']} chunks from {result['files']} file(s) "
                f"into '{result['domain']}'."
            )
        else:
            st.sidebar.error(_error_text(response))
    except httpx.HTTPError as exc:
        st.sidebar.error(f"Could not reach the API: {exc}")

_render_domain_stats(api_url, api_key, domain, domain_valid)

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            _render_sources(message.get("sources", []))

prompt = st.chat_input("Ask a question about this domain...")
if prompt:
    if not api_url:
        st.error("Enter the Backend API URL in the sidebar first.")
    elif not domain_valid:
        st.error("Fix the domain name in the sidebar first.")
    else:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        history = [
            {"role": message["role"], "content": message["content"]}
            for message in st.session_state.messages[:-1]
            if message["role"] in {"user", "assistant"}
        ][-12:]
        payload = {
            "question": prompt,
            "domain": domain,
            "history": history,
            "user_id": st.session_state.client_id,
        }

        with st.chat_message("assistant"):
            placeholder = st.empty()
            answer_parts: list[str] = []
            sources: list[dict] = []
            error: str | None = None

            try:
                with httpx.stream(
                    "POST",
                    f"{api_url}/chat/stream",
                    headers=_request_headers(api_key, gemini_api_key),
                    json=payload,
                    timeout=httpx.Timeout(120.0, connect=10.0),
                ) as response:
                    if response.status_code != 200:
                        response.read()
                        error = _error_text(response)
                    else:
                        event_name: str | None = None
                        for line in response.iter_lines():
                            if not line:
                                event_name = None
                                continue
                            if line.startswith("event:"):
                                event_name = line[6:].strip()
                                continue
                            if not line.startswith("data:"):
                                continue
                            try:
                                data = json.loads(line[5:].strip())
                            except json.JSONDecodeError:
                                continue

                            if event_name == "token" and isinstance(data, str):
                                answer_parts.append(data)
                                placeholder.markdown("".join(answer_parts) + "▌")
                            elif event_name == "sources" and isinstance(data, list):
                                sources = data
                            elif event_name == "error":
                                if isinstance(data, dict):
                                    error = str(data.get("detail", "Streaming failed."))
                                else:
                                    error = str(data)
                                break
                            elif event_name == "done":
                                placeholder.markdown("".join(answer_parts))
                                break
            except httpx.HTTPError as exc:
                error = f"Could not reach the API: {exc}"

            answer = "".join(answer_parts).strip()
            if answer:
                placeholder.markdown(answer)
                st.session_state.messages.append(
                    {"role": "assistant", "content": answer, "sources": sources}
                )
                _render_sources(sources)
            else:
                placeholder.empty()
                st.session_state.messages.pop()

            if error:
                st.error(error)
