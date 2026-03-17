import streamlit as st

import sys
import os

from streamlit import logger

from orchestration.conversation_pipeline import _store_turn

# Add root to path — fixes ModuleNotFoundError
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
from config.settings import get_settings
# ... rest of imports



import httpx
from config.settings import get_settings
import os
settings = get_settings()

# ============================================================
# PAGE CONFIG — must be first Streamlit call
# ============================================================
st.set_page_config(
    page_title="RAG System",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# CONSTANTS
# ============================================================

# TO
API_HOST = os.getenv("API_HOST", "localhost")
API_PORT = os.getenv("API_PORT", "8000")
API_BASE = f"http://{API_HOST}:{API_PORT}/api"
settings = get_settings()

DEFAULT_USER = "default_user"


# ============================================================
# SESSION STATE INIT
# ============================================================
def init_session_state():
    """
    Initializes all session state variables.
    Called once on app load.
    """
    if "session_id" not in st.session_state:
        st.session_state.session_id = _create_new_session()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    if "citations" not in st.session_state:
        st.session_state.citations = []

    if "documents" not in st.session_state:
        st.session_state.documents = []

    if "user_id" not in st.session_state:
        st.session_state.user_id = DEFAULT_USER

    if "last_intent" not in st.session_state:
        st.session_state.last_intent = ""

    if "uploading" not in st.session_state:
        st.session_state.uploading = False


# ============================================================
# SIDEBAR
# ============================================================
def render_sidebar():
    """
    Renders left sidebar with:
    - New chat button
    - File uploader
    - Document list
    - System status
    """
    with st.sidebar:
        st.title("🔍 RAG System")
        st.divider()

        # --- New Chat ---
        if st.button(
            "➕ New Chat",
            use_container_width=True,
            type="primary"
        ):
            _handle_new_chat()

        st.divider()

        # --- File Upload ---
        st.subheader("📁 Upload Documents")

        uploaded_files = st.file_uploader(
            "Drop files here",
            type=[
                "pdf", "docx", "doc",
                "png", "jpg", "jpeg",
                "csv", "xlsx", "xls",
                "txt", "md"
            ],
            accept_multiple_files=True,
            label_visibility="collapsed"
        )

        enrich = st.checkbox(
            "Enrich with AI metadata",
            value=False,
            help="Uses Gemini to extract topics + summary. Slower."
        )

        if uploaded_files:
            if st.button(
                f"📤 Upload {len(uploaded_files)} file(s)",
                use_container_width=True
            ):
                _handle_upload(uploaded_files, enrich)

        st.divider()

        # --- Document List ---
        st.subheader("📚 Documents")
        _render_document_list()

        st.divider()

        # --- System Info ---
        with st.expander("⚙️ System Info"):
            st.caption(f"Session: {st.session_state.session_id[:8]}...")
            st.caption(f"User: {st.session_state.user_id}")
            st.caption(f"LLM Mode: {settings.llm_mode}")
            if st.session_state.last_intent:
                st.caption(f"Last intent: {st.session_state.last_intent}")

            if st.button("🗑️ Clear Memory", use_container_width=True):
                _handle_clear_memory()


# ============================================================
# MAIN CHAT AREA
# ============================================================
def render_chat():
    """
    Renders main chat interface.
    Shows message history + streaming input.
    """
    st.title("💬 Chat")

    # --- Message History ---
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

            # Show citations if assistant message
            if (
                msg["role"] == "assistant" and
                msg.get("citations")
            ):
                _render_citations(msg["citations"])

    # --- Chat Input ---
    if query := st.chat_input("Ask anything..."):
        _handle_query(query)


# ============================================================
# HANDLE QUERY
# ============================================================
def _handle_query(query: str):
    """
    Processes user query:
    1. Show user message
    2. Build chat history
    3. Stream response
    4. Show citations
    5. Save to session state
    """
    from orchestration.conversation_pipeline import build_chat_history

    # Show user message
    with st.chat_message("user"):
        st.markdown(query)

    st.session_state.messages.append({
        "role":    "user",
        "content": query
    })

    # Build chat history for context
    chat_history = build_chat_history(
        messages=st.session_state.messages,
        max_turns=5
    )

    # Stream assistant response
    with st.chat_message("assistant"):
        response_placeholder = st.empty()
        full_response = ""

        try:
            with httpx.Client(timeout=300.0) as client:
                with client.stream(
                    "POST",
                    f"{API_BASE}/query/stream",
                    json={
                        "query":      query,
                        "session_id": st.session_state.session_id,
                        "user_id":    st.session_state.user_id,
                        "stream":     True
                    },
                    timeout=300.0
                ) as response:

                    # Read intent from headers
                    intent = response.headers.get("x-intent", "")
                    if intent:
                        st.session_state.last_intent = intent

                    # Stream tokens
                    for chunk in response.iter_bytes():
                        if chunk:
                             text = chunk.decode("utf-8", errors="ignore")
                             full_response += text
                             response_placeholder.markdown(
                                full_response + "▌"
                            )
            # Final response without cursor
            response_placeholder.markdown(full_response)

        except httpx.TimeoutException:
            full_response = "Request timed out. Please try again."
            response_placeholder.error(full_response)
        except Exception as e:
            full_response = f"Error: {str(e)}"
            response_placeholder.error(full_response)

    # Fetch citations separately
    citations = []
    st.session_state.citations = citations

    if citations:
        _render_citations(citations)

    # Save assistant message
    st.session_state.messages.append({
        "role":      "assistant",
        "content":   full_response,
        "citations": citations
    })


# ============================================================
# RENDER CITATIONS
# ============================================================
def _render_citations(citations: list[dict]):
    """
    Renders citation cards below assistant message.
    """
    if not citations:
        return

    with st.expander(f"📄 Sources ({len(citations)})"):
        for i, citation in enumerate(citations, 1):
            col1, col2 = st.columns([3, 1])

            with col1:
                file_name = citation.get("file_name", "Unknown")
                section   = citation.get("section_h1", "")
                st.markdown(f"**[{i}] {file_name}**")
                if section:
                    st.caption(f"📂 {section}")

            with col2:
                page = citation.get("page_number")
                if page:
                    st.caption(f"Page {page}")

                chunk_type = citation.get("chunk_type", "")
                if chunk_type in ("table", "image"):
                    st.caption(
                        f"{'📊' if chunk_type == 'table' else '🖼️'} "
                        f"{chunk_type.upper()}"
                    )

                score = citation.get("rerank_score")
                if score:
                    st.caption(f"Score: {score:.2f}")

            st.divider()


# ============================================================
# RENDER DOCUMENT LIST
# ============================================================
def _render_document_list():
    """
    Renders list of uploaded documents in sidebar.
    Shows metadata + delete button per document.
    """
    try:
        with httpx.Client(timeout=10.0) as client:
            response = client.get(f"{API_BASE}/documents")
            if response.status_code == 200:
                data = response.json()
                documents = data.get("documents", [])
                st.session_state.documents = documents
            else:
                documents = []
    except Exception:
        documents = st.session_state.documents

    if not documents:
        st.caption("No documents uploaded yet")
        return

    for doc in documents:
        file_name = doc.get("file_name", "Unknown")
        file_type = doc.get("file_type", "")
        file_hash = doc.get("file_hash", "")

        # File type emoji
        emoji = {
            "pdf":   "📄",
            "docx":  "📝",
            "image": "🖼️",
            "csv":   "📊",
            "excel": "📊",
            "text":  "📃"
        }.get(file_type, "📁")

        col1, col2 = st.columns([4, 1])

        with col1:
            st.caption(f"{emoji} {file_name[:25]}")
            if doc.get("total_pages"):
                st.caption(
                    f"   {doc['total_pages']} pages · "
                    f"{doc.get('file_size_kb', 0):.0f}KB"
                )

        with col2:
            if st.button(
                "🗑️",
                key=f"del_{file_hash}",
                help=f"Delete {file_name}"
            ):
                _handle_delete(file_hash, file_name)


# ============================================================
# HANDLE UPLOAD
# ============================================================
def _handle_upload(
    uploaded_files,
    enrich: bool = False
):
    """
    Uploads files to FastAPI ingestion endpoint.
    Shows progress per file.
    """
    progress = st.sidebar.progress(0)
    status   = st.sidebar.empty()

    for i, file in enumerate(uploaded_files):
        status.info(f"Uploading {file.name}...")

        try:
            with httpx.Client(timeout=300.0) as client:
                response = client.post(
                    f"{API_BASE}/upload",
                    files={"file": (file.name, file.read(), file.type)},
                    data={
                        "user_id":         st.session_state.user_id,
                        "enrich_with_llm": str(enrich).lower()
                    }
                )

            result = response.json()

            if result.get("success"):
                status.success(
                    f"✅ {file.name} — "
                    f"{result.get('indexed', 0)} chunks indexed"
                )
            else:
                status.error(
                    f"❌ {file.name} — "
                    f"{result.get('error', 'Unknown error')}"
                )

        except Exception as e:
            status.error(f"❌ {file.name} — {str(e)}")

        progress.progress((i + 1) / len(uploaded_files))

    progress.empty()
    st.rerun()


# ============================================================
# HANDLE NEW CHAT
# ============================================================
def _handle_new_chat():
    """
    Creates new chat session.
    Clears message history.
    Keeps documents.
    """
    new_session = _create_new_session()
    st.session_state.session_id = new_session
    st.session_state.messages   = []
    st.session_state.citations  = []
    st.session_state.last_intent = ""
    st.success("New chat started!")
    st.rerun()


# ============================================================
# HANDLE DELETE
# ============================================================
def _handle_delete(file_hash: str, file_name: str):
    """
    Deletes document from Qdrant.
    """
    try:
        with httpx.Client(timeout=30.0) as client:
            response = client.delete(
                f"{API_BASE}/document/{file_hash}"
            )

        if response.status_code == 200:
            st.sidebar.success(f"Deleted: {file_name}")
            st.rerun()
        else:
            st.sidebar.error(f"Delete failed: {file_name}")

    except Exception as e:
        st.sidebar.error(f"Error: {str(e)}")


# ============================================================
# HANDLE CLEAR MEMORY
# ============================================================
def _handle_clear_memory():
    """
    Clears all mem0 memory for current user.
    """
    try:
        with httpx.Client(timeout=10.0) as client:
            client.delete(
                f"{API_BASE}/chat/memory/"
                f"{st.session_state.user_id}"
            )
        st.session_state.messages = []
        st.sidebar.success("Memory cleared")
        st.rerun()
    except Exception as e:
        st.sidebar.error(f"Error: {str(e)}")


# ============================================================
# FETCH CITATIONS
# ============================================================
def _fetch_citations(query: str) -> list[dict]:
    """
    Fetches citations for last query via non-streaming endpoint.
    Called after streaming response to get structured citations.
    """
    try:
        with httpx.Client(timeout=30.0) as client:
            response = client.post(
                f"{API_BASE}/query",
                json={
                    "query":      query,
                    "session_id": st.session_state.session_id,
                    "user_id":    st.session_state.user_id,
                    "stream":     False
                }
            )

        if response.status_code == 200:
            data = response.json()
            return data.get("citations", [])

    except Exception as e:
        pass

    return []


# ============================================================
# CREATE NEW SESSION
# ============================================================
def _create_new_session() -> str:
    """
    Creates new session via API.
    Falls back to UUID if API unavailable.
    """
    try:
        with httpx.Client(timeout=5.0) as client:
            response = client.post(
                f"{API_BASE}/chat/new",
                json={"user_id": DEFAULT_USER}
            )
        if response.status_code == 200:
            return response.json().get("session_id", _fallback_session())
    except Exception:
        pass

    return _fallback_session()




def _fallback_session() -> str:
    """Generates local UUID session if API unavailable."""
    import uuid
    return str(uuid.uuid4())


# ============================================================
# CACHED RESOURCES — prevent reload on every interaction
# ============================================================
@st.cache_resource
def get_api_client():
    """Cached httpx client for reuse."""
    return httpx.Client(timeout=120.0)


# ============================================================
# MAIN
# ============================================================
def main():
    init_session_state()
    render_sidebar()
    render_chat()


if __name__ == "__main__":
    main()