import uuid
from datetime import datetime
from utils.logger import get_logger
from config.settings import get_settings

logger = get_logger(__name__)
settings = get_settings()


# ============================================================
# INIT MEM0 — lazy initialization
# Uses Ollama + Qdrant — no external API needed
# ============================================================
_memory = None

def get_memory_client():
    global _memory
    if _memory is not None:
        return _memory

    try:
        from mem0 import Memory

        config = {
            "llm": {
                "provider": "ollama",
                "config": {
                    "model": "phi3.5",
                    "ollama_base_url": "http://localhost:11434"
                }
            },
            "embedder": {
                "provider": "ollama",
                "config": {
                    "model": "nomic-embed-text",
                    "ollama_base_url": "http://localhost:11434"
                }
            },
            "vector_store": {
                "provider": "qdrant",
                "config": {
                    "host": "localhost",
                    "port": 6333,
                    "collection_name": "mem0_memories"
                }
            }
        }

        _memory = Memory.from_config(config)
        logger.info("mem0 initialized with Ollama + Qdrant")
        return _memory

    except Exception as e:
        logger.error(f"mem0 init failed: {e}")
        return None


# ============================================================
# SESSION — NEW CHAT
# ============================================================
def create_new_session() -> str:
    session_id = str(uuid.uuid4())
    logger.info(f"New session: {session_id}")
    return session_id


# ============================================================
# STORE MESSAGE
# ============================================================
def store_message(
    session_id: str,
    user_id: str,
    user_message: str,
    assistant_message: str
) -> None:
    pass


# ============================================================
# RETRIEVE PAST CONTEXT
# ============================================================
def get_recent_context(
    user_id: str,
    current_query: str
) -> str:
    try:
        mem = get_memory_client()
        if mem is None:
            return ""

        results = mem.search(
            query=current_query,
            user_id=user_id,
            limit=settings.mem0_history_limit
        )

        if not results or not results.get("results"):
            return ""

        context_lines = []
        for i, item in enumerate(results["results"], 1):
            memory_text = item.get("memory", "")
            if memory_text:
                context_lines.append(f"[Past context {i}]: {memory_text}")

        return "\n".join(context_lines)

    except Exception as e:
        logger.warning(f"Failed to retrieve context: {e}")
        return ""


# ============================================================
# GET SESSION HISTORY
# ============================================================
def get_session_history(
    user_id: str,
    session_id: str
) -> list[dict]:
    try:
        mem = get_memory_client()
        if mem is None:
            return []

        all_memories = mem.get_all(user_id=user_id)

        if not all_memories or not all_memories.get("results"):
            return []

        return [
            m for m in all_memories["results"]
            if m.get("metadata", {}).get("session_id") == session_id
        ]

    except Exception as e:
        logger.error(f"Failed to get session history: {e}")
        return []


# ============================================================
# CLEAR MEMORY
# ============================================================
def clear_user_memory(user_id: str) -> None:
    try:
        mem = get_memory_client()
        if mem is None:
            return

        mem.delete_all(user_id=user_id)
        logger.info(f"Cleared memory for user: {user_id}")

    except Exception as e:
        logger.error(f"Failed to clear memory: {e}")
# ```

# ---

# ## Key Changes
# ```
# google provider     →  removed — mem0 doesn't support it
# ollama provider     →  phi3.5 for LLM
# nomic-embed-text    →  for embeddings — already installed ✅
# lazy init           →  _memory = None, initialized on first use
#                         won't crash API startup if mem0 fails
# if mem is None      →  every function gracefully skips
#                         if mem0 fails, app still works