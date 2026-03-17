import asyncio
from utils.logger import get_logger
from config.settings import get_settings

logger = get_logger(__name__)
settings = get_settings()


# ============================================================
# CONVERSATION PIPELINE
# Manages full conversation lifecycle:
# - New chat session creation
# - Query processing with streaming
# - Response collection + storage
# - Session history management
# ============================================================


# ============================================================
# PROCESS QUERY — main entry point
# ============================================================
async def process_query(
    query: str,
    session_id: str,
    user_id: str,
    chat_history: list[dict] = None,
    explicit_filters: dict = None,
    stream: bool = True
) -> dict:
    """
    Main entry point for every user message.
    Handles full conversation turn:
    1. Route query to correct pipeline
    2. Stream or collect response
    3. Store conversation in mem0
    4. Return response + citations + metadata
    """
    logger.info(
        f"Processing query — "
        f"user: {user_id}, "
        f"session: {session_id}"
    )

    try:
        # Step 1 — route query
        from orchestration.intent_router import route_query

        routed = await route_query(
            query=query,
            session_id=session_id,
            user_id=user_id,
            chat_history=chat_history,
            explicit_filters=explicit_filters
        )

        response_stream = routed.get("stream")
        citations       = routed.get("citations", [])
        intent          = routed.get("intent", "DOCUMENT")
        pipeline        = routed.get("pipeline", "document")

        if stream:
            # Return stream directly to FastAPI
            # FastAPI streams to client
            # Store conversation after stream completes
            return {
                "stream":    _wrap_stream_with_storage(
                    stream=response_stream,
                    session_id=session_id,
                    user_id=user_id,
                    query=query
                ),
                "citations":  citations,
                "intent":     intent,
                "pipeline":   pipeline,
                "session_id": session_id,
            }

        else:
            # Collect full response then return
            full_response = await _collect_stream(response_stream)

            # Store conversation
            await _store_turn(
                session_id=session_id,
                user_id=user_id,
                query=query,
                response=full_response
            )

            return {
                "response":   full_response,
                "citations":  citations,
                "intent":     intent,
                "pipeline":   pipeline,
                "session_id": session_id,
            }

    except Exception as e:
        logger.error(f"Query processing failed: {e}")
        return _error_response(session_id, str(e))


# ============================================================
# STREAM WRAPPER — stores after stream completes
# ============================================================
async def _wrap_stream_with_storage(
    stream,
    session_id: str,
    user_id: str,
    query: str
):
    """
    Wraps response stream.
    Yields tokens to client.
    Collects full response.
    Stores in mem0 after stream ends.
    """
    full_response = []

    try:
        async for token in stream:
            full_response.append(token)
            yield token

    except Exception as e:
        logger.error(f"Stream error: {e}")
        yield f"\n[Error during streaming: {str(e)}]"

    finally:
        # Store complete conversation after streaming done
        complete_response = "".join(full_response)
        if complete_response:
            await _store_turn(
                session_id=session_id,
                user_id=user_id,
                query=query,
                response=complete_response
            )


# ============================================================
# COLLECT STREAM — non streaming mode
# ============================================================
async def _collect_stream(stream) -> str:
    """
    Collects all tokens from stream into single string.
    Used for non-streaming responses.
    """
    tokens = []
    try:
        async for token in stream:
            tokens.append(token)
    except Exception as e:
        logger.error(f"Stream collection failed: {e}")

    return "".join(tokens)


# ============================================================
# STORE CONVERSATION TURN
# ============================================================
async def _store_turn(
    session_id: str,
    user_id: str,
    query: str,
    response: str
) -> None:
    """
    Stores conversation turn in mem0.
    Called after every complete response.
    """
    try:
        from memory.mem0_client import store_message

        store_message(
            session_id=session_id,
            user_id=user_id,
            user_message=query,
            assistant_message=response
        )
        logger.debug(
            f"Turn stored — "
            f"session: {session_id}, "
            f"query length: {len(query)}, "
            f"response length: {len(response)}"
        )

    except Exception as e:
        logger.error(f"Failed to store turn: {e}")


# ============================================================
# NEW CHAT SESSION
# ============================================================
def create_new_chat(user_id: str) -> dict:
    """
    Creates a new chat session.
    Called when user clicks 'New Chat'.
    Returns new session_id + empty history.
    """
    from memory.mem0_client import create_new_session

    session_id = create_new_session()

    logger.info(
        f"New chat created — "
        f"user: {user_id}, "
        f"session: {session_id}"
    )

    return {
        "session_id":  session_id,
        "user_id":     user_id,
        "chat_history": [],
        "message":     "New chat started"
    }


# ============================================================
# GET SESSION HISTORY
# ============================================================
async def get_session_history(
    session_id: str,
    user_id: str
) -> list[dict]:
    """
    Returns chat history for current session.
    Used to restore conversation on page refresh.
    """
    try:
        from memory.mem0_client import get_session_history

        history = get_session_history(
            user_id=user_id,
            session_id=session_id
        )

        logger.debug(
            f"Session history fetched — "
            f"{len(history)} messages"
        )
        return history

    except Exception as e:
        logger.error(f"Failed to get session history: {e}")
        return []


# ============================================================
# BUILD CHAT HISTORY FOR PROMPT
# From Streamlit session_state messages
# ============================================================
def build_chat_history(
    messages: list[dict],
    max_turns: int = 5
) -> list[dict]:
    """
    Builds chat history list from Streamlit messages.
    Limits to last max_turns exchanges.
    Formats for LLM prompt injection.

    messages format (Streamlit):
        [{"role": "user", "content": "..."},
         {"role": "assistant", "content": "..."}]
    """
    if not messages:
        return []

    # Take last max_turns * 2 messages (user + assistant pairs)
    recent = messages[-(max_turns * 2):]

    history = []
    for msg in recent:
        role    = msg.get("role", "user")
        content = msg.get("content", "").strip()

        if content:
            history.append({
                "role":    role,
                "content": content
            })

    return history


# ============================================================
# CLEAR SESSION MEMORY
# ============================================================
async def clear_session(user_id: str) -> dict:
    """
    Clears all memory for a user.
    Called when user explicitly wants to reset.
    """
    try:
        from memory.mem0_client import clear_user_memory

        clear_user_memory(user_id=user_id)

        logger.info(f"Memory cleared for user: {user_id}")

        return {
            "success": True,
            "message": "Memory cleared successfully"
        }

    except Exception as e:
        logger.error(f"Failed to clear memory: {e}")
        return {
            "success": False,
            "error":   str(e)
        }


# ============================================================
# FORMAT RESPONSE FOR FRONTEND
# ============================================================
def format_response(
    response: str,
    citations: list[dict],
    intent: str,
    pipeline: str
) -> dict:
    """
    Formats complete response for frontend display.
    Adds citation markers to response text.
    Returns structured response object.
    """
    # Add citation markers to response
    marked_response = _add_citation_markers(response, citations)

    return {
        "response":        marked_response,
        "raw_response":    response,
        "citations":       citations,
        "citation_count":  len(citations),
        "intent":          intent,
        "pipeline":        pipeline,
        "has_citations":   len(citations) > 0,
    }


def _add_citation_markers(
    response: str,
    citations: list[dict]
) -> str:
    """
    Adds [1], [2] markers to response text.
    Appends numbered reference list at end.
    """
    if not citations:
        return response

    # Append citation list at end of response
    citation_lines = ["\n\n---\n**Sources:**"]

    for i, citation in enumerate(citations, 1):
        file_name   = citation.get("file_name", "Unknown")
        page        = citation.get("page_number")
        section     = citation.get("section_h1", "")
        chunk_type  = citation.get("chunk_type", "text")

        # Build citation line
        line = f"[{i}] **{file_name}**"
        if page:
            line += f" — Page {page}"
        if section:
            line += f" — {section}"
        if chunk_type in ("table", "image"):
            line += f" [{chunk_type.upper()}]"

        citation_lines.append(line)

    return response + "\n".join(citation_lines)


# ============================================================
# ERROR RESPONSE
# ============================================================
def _error_response(session_id: str, error: str) -> dict:
    """
    Returns error response in standard format.
    """
    async def _error_stream():
        yield f"I encountered an error processing your query: {error}"

    return {
        "stream":     _error_stream(),
        "citations":  [],
        "intent":     "error",
        "pipeline":   "error",
        "session_id": session_id,
        "error":      error


    }
#     
# ```

# ---

# ## Key Things to Understand
# ```
# _wrap_stream_with_storage   →  CRITICAL design
#                                 yields tokens to client simultaneously
#                                 collects them in full_response list
#                                 stores in mem0 in finally block
#                                 finally always runs — even if stream errors

# create_new_chat()           →  creates fresh session_id
#                                 does NOT clear past memory
#                                 past chats still available via mem0
#                                 new session = clean slate UI
#                                 old sessions = still searchable context

# build_chat_history()        →  called before every query
#                                 takes Streamlit session_state.messages
#                                 limits to last 5 turns
#                                 formats for LLM prompt

# _add_citation_markers()     →  appends numbered source list
#                                 [1] filename — page — section
#                                 matches academic citation style
#                                 frontend renders as formatted list

# max_turns = 5               →  matches mem0_history_limit in settings
#                                 consistent limit everywhere
#                                 prevents context window overflow
# ```

# ---

# ## Conversation Flow
# ```
# User sends message
#         ↓
# process_query()
#         ↓
# route_query()           →  intent + pipeline selected
#         ↓
# _wrap_stream_with_storage()
#         ├── yield token  →  FastAPI → client (real time)
#         ├── yield token  →  FastAPI → client
#         ├── ...
#         └── finally:
#             _store_turn()  →  mem0 stores full turn
#         ↓
# return citations + metadata to frontend
# ```

# ---

# ## Orchestration Layer — Fully Complete
# ```
# orchestration/intent_router.py        ✅
# orchestration/rag_pipeline.py         ✅
# orchestration/conversation_pipeline.py ✅
# ```

# ---

# ## Full Stack Progress
# ```
# config/settings.py              ✅
# utils/logger.py                 ✅
# utils/file_utils.py             ✅
# utils/token_counter.py          ✅
# memory/mem0_client.py           ✅
# ingestion/*                     ✅  (6 files)
# chunking/*                      ✅  (2 files)
# embedding/*                     ✅  (3 files)
# vectordb/*                      ✅  (3 files)
# retrieval/*                     ✅  (3 files)
# llm/*                           ✅  (3 files)
# orchestration/*                 ✅  (3 files)
# api/*                           ←  next
# frontend/*                      ←  after api