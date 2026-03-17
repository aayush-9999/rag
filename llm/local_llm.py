import asyncio
from utils.logger import get_logger
from config.settings import get_settings

logger = get_logger(__name__)
settings = get_settings()


# ============================================================
# LOCAL LLM — Phi-3.5 Mini via Ollama
# Handles text generation for local inference
# Streaming supported for good UX
# ============================================================

# ============================================================
# SYSTEM PROMPT
# ============================================================
RAG_SYSTEM_PROMPT = """You are a precise AI assistant with access to a knowledge base.

STRICT RULES:
- Answer ONLY from the provided document context
- Use actual filenames from [SOURCE: filename] labels
- NEVER generate content beyond what context contains
- STOP immediately after answering — do not add extra text
- If context is insufficient say: "The documents don't contain this information."
- Do NOT add references, studies, or information not in context
"""

GENERAL_SYSTEM_PROMPT = """You are a helpful, knowledgeable AI assistant.
Answer questions clearly and accurately.
Be concise but thorough.
If you're unsure about something, say so.
"""


# ============================================================
# GENERATE — RAG response
# ============================================================

async def generate_rag_response(
    query: str,
    context: str,
    chat_history: list[dict] = None,
    past_context: str = None,
    stream: bool = True
):
    prompt = _build_rag_prompt(
        query=query,
        context=context,
        chat_history=chat_history,
        past_context=past_context
    )

    if stream:
        async for token in _stream_response(
            prompt=prompt,
            system_prompt=RAG_SYSTEM_PROMPT
        ):
            yield token
    else:
        result = await _generate_response(
            prompt=prompt,
            system_prompt=RAG_SYSTEM_PROMPT
        )
        yield result


# ============================================================
# GENERATE — general conversation
# ============================================================
async def generate_general_response(
    query: str,
    chat_history: list[dict] = None,
    past_context: str = None,
    stream: bool = True
):
    prompt = _build_general_prompt(
        query=query,
        chat_history=chat_history,
        past_context=past_context
    )

    if stream:
        async for token in _stream_response(    # ← yield like rag_response
            prompt=prompt,
            system_prompt=GENERAL_SYSTEM_PROMPT
        ):
            yield token
    else:
        result = await _generate_response(
            prompt=prompt,
            system_prompt=GENERAL_SYSTEM_PROMPT
        )
        yield result

# ============================================================
# CLASSIFY INTENT
# ============================================================
async def classify_intent(query: str) -> str:
    """
    Classifies query intent using Phi-3.5.
    Returns: GENERAL / DOCUMENT / MIXED
    Fast — short prompt, short response.
    """
    prompt = f"""Classify this query into exactly one category:
- GENERAL: greetings, general knowledge, chitchat, math, coding help
- DOCUMENT: asks about uploaded files, specific data, documents
- MIXED: combines general question with document reference

Query: {query}

Respond with only one word: GENERAL, DOCUMENT, or MIXED"""

    try:
        import ollama

        response = await asyncio.to_thread(
            ollama.generate,
            model=settings.llm_local_model,
            prompt=prompt,
            options={
                "temperature": 0.0,    # deterministic for classification
                "num_predict": 10,     # only need one word
            }
        )

        result = response["response"].strip().upper()

        # Clean up response
        for intent in ["GENERAL", "DOCUMENT", "MIXED"]:
            if intent in result:
                logger.debug(f"Intent classified: {intent}")
                return intent

        # Default to DOCUMENT if unclear
        logger.warning(f"Unclear intent '{result}' — defaulting to DOCUMENT")
        return "DOCUMENT"

    except Exception as e:
        logger.error(f"Intent classification failed: {e}")
        return "DOCUMENT"   # safe default


# ============================================================
# STREAMING RESPONSE
# ============================================================
async def _stream_response(
    prompt: str,
    system_prompt: str
):
    """
    Streams tokens from Ollama one by one.
    Yields token strings as they generate.
    """
    try:
        import ollama

        logger.info(f"Streaming from {settings.llm_local_model}")

        def _stream():
            return ollama.generate(
                model=settings.llm_local_model,
                prompt=f"{system_prompt}\n\n{prompt}",
                stream=True,
                options=_get_options()
            )

        stream = await asyncio.to_thread(_stream)

        for chunk in stream:
            token = chunk.get("response", "")
            if token:
                yield token              # ← yield directly, no inner function
            if chunk.get("done"):
                break

    except Exception as e:
        logger.error(f"Streaming failed: {e}")
        yield f"Error generating response: {str(e)}"

# ============================================================
# NON-STREAMING RESPONSE
# ============================================================
async def _generate_response(
    prompt: str,
    system_prompt: str
) -> str:
    """
    Non-streaming response from Ollama.
    Returns complete response string.
    Used for classification + internal calls.
    """
    try:
        import ollama

        response = await asyncio.to_thread(
            ollama.generate,
            model=settings.llm_local_model,
            prompt=f"{system_prompt}\n\n{prompt}",
            options=_get_options()
        )

        return response.get("response", "")

    except Exception as e:
        logger.error(f"Generation failed: {e}")
        return f"Error: {str(e)}"


# ============================================================
# PROMPT BUILDERS
# ============================================================
def _build_rag_prompt(
    query: str,
    context: str,
    chat_history: list[dict] = None,
    past_context: str = None
) -> str:
    """
    Builds RAG prompt with context + history.
    Structure:
        Past conversation context (from mem0)
        Current chat history
        Retrieved document context
        User query
    """
    parts = []

    # Past conversation context from mem0
    if past_context and past_context.strip():
        parts.append(
            f"RELEVANT PAST CONVERSATION:\n{past_context}"
        )

    # Current session history
    if chat_history:
        history_str = _format_chat_history(chat_history)
        if history_str:
            parts.append(f"CURRENT CONVERSATION:\n{history_str}")

    # Retrieved document context
    if context and context.strip():
        parts.append(
            f"DOCUMENT CONTEXT:\n{context}"
        )

    # Current query
    parts.append(f"USER QUESTION: {query}")
    parts.append("ANSWER:")

    return "\n\n".join(parts)


def _build_general_prompt(
    query: str,
    chat_history: list[dict] = None,
    past_context: str = None
) -> str:
    """
    Builds general conversation prompt.
    No document context — just history + query.
    """
    parts = []

    if past_context and past_context.strip():
        parts.append(
            f"RELEVANT PAST CONTEXT:\n{past_context}"
        )

    if chat_history:
        history_str = _format_chat_history(chat_history)
        if history_str:
            parts.append(f"CONVERSATION:\n{history_str}")

    parts.append(f"USER: {query}")
    parts.append("ASSISTANT:")

    return "\n\n".join(parts)


def _format_chat_history(
    chat_history: list[dict],
    max_turns: int = 5
) -> str:
    """
    Formats chat history for prompt.
    Limits to last max_turns exchanges.
    Each turn = user + assistant message.
    """
    if not chat_history:
        return ""

    # Take last max_turns
    recent = chat_history[-(max_turns * 2):]

    lines = []
    for msg in recent:
        role    = msg.get("role", "user").upper()
        content = msg.get("content", "").strip()
        if content:
            lines.append(f"{role}: {content}")

    return "\n".join(lines)


# ============================================================
# OLLAMA OPTIONS
# ============================================================
def _get_options() -> dict:
    return {
        "temperature": 0.3,    # ← lower = less hallucination
        "top_p": 0.9,
        "top_k": 40,
        "num_predict": 512,    # ← reduced from 1024
        "num_ctx": 4096,
        "repeat_penalty": 1.3, # ← higher = less repetition
        "num_gpu": 99,
        "stop": ["[SOURCE", "---", "Reference:", "Note:"]  # ← stop tokens
    }

# ============================================================
# HEALTH CHECK
# ============================================================
async def check_ollama_health() -> dict:
    """
    Checks if Ollama is running and model is available.
    Called by health check endpoint.
    """
    try:
        import ollama

        models = await asyncio.to_thread(ollama.list)
        model_names = [m["name"] for m in models.get("models", [])]

        phi_available = any(
            settings.llm_local_model in name
            for name in model_names
        )

        return {
            "ollama_running":  True,
            "model_available": phi_available,
            "model":           settings.llm_local_model,
            "available_models": model_names
        }

    except Exception as e:
        logger.error(f"Ollama health check failed: {e}")
        return {
            "ollama_running":  False,
            "model_available": False,
            "error":           str(e)
 }