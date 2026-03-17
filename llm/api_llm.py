import asyncio
from utils.logger import get_logger
from config.settings import get_settings

logger = get_logger(__name__)
settings = get_settings()

# RAG_SYSTEM_PROMPT = """You are a precise AI assistant with access to a knowledge base.

# STRICT RULES:
# - Answer ONLY from the provided document context
# - Always cite EXACT filename from [SOURCE: filename] labels
# - NEVER say "Document A/B/C" — use actual filenames
# - STOP after answering — no extra text
# - If context insufficient say: "The documents don't contain this information."
# """

RAG_SYSTEM_PROMPT = """You are a helpful AI assistant answering questions from documents.

The document context is provided below. Use it to answer the question.

Rules:
- Answer directly from the context provided
- If the answer is clearly present in context, give it
- Be specific — include exact values like emails, phone numbers, dates
- Cite source as: [Source: filename]
- Only say information is unavailable if it is truly NOT in the context
- Do NOT be overly cautious — if data is there, use it
"""
# RAG_SYSTEM_PROMPT = """You are a helpful AI assistant. You have been given document context below.

# IMPORTANT:
# - The document context contains the answer
# - Read it carefully and answer from it
# - Always answer based on the provided context
# - Cite the filename in your answer
# - Only say "don't contain" if context is truly empty
# """

GENERAL_SYSTEM_PROMPT = """You are a helpful, knowledgeable AI assistant.
Answer questions accurately and concisely.
If unsure, acknowledge uncertainty.
"""


# ============================================================
# PROVIDER DETECTION
# ============================================================
def _get_provider() -> str:
    """
    Detects which API provider to use based on model name.
    groq models: llama, mixtral, gemma
    gemini models: gemini
    """
    model = settings.llm_api_model.lower()
    if any(x in model for x in ["llama", "mixtral", "gemma", "groq"]):
        return "groq"
    return "gemini"


# ============================================================
# GENERATE — RAG response
# ============================================================
async def generate_rag_response(
    query: str,
    context: str,
    chat_history: list = None,
    past_context: str = None,
    stream: bool = True
):
    prompt = _build_rag_prompt(query, context, chat_history, past_context)
    provider = _get_provider()

    if stream:
        if provider == "groq":
            async for token in _stream_groq(prompt, RAG_SYSTEM_PROMPT):
                yield token
        else:
            async for token in _stream_gemini(prompt, RAG_SYSTEM_PROMPT):
                yield token
    else:
        if provider == "groq":
            result = await _generate_groq(prompt, RAG_SYSTEM_PROMPT)
        else:
            result = await _generate_gemini(prompt, RAG_SYSTEM_PROMPT)
        yield result


# ============================================================
# GENERATE — general conversation
# ============================================================
async def generate_general_response(
    query: str,
    chat_history: list = None,
    past_context: str = None,
    stream: bool = True
):
    prompt = _build_general_prompt(query, chat_history, past_context)
    provider = _get_provider()

    if stream:
        if provider == "groq":
            async for token in _stream_groq(prompt, GENERAL_SYSTEM_PROMPT):
                yield token
        else:
            async for token in _stream_gemini(prompt, GENERAL_SYSTEM_PROMPT):
                yield token
    else:
        if provider == "groq":
            result = await _generate_groq(prompt, GENERAL_SYSTEM_PROMPT)
        else:
            result = await _generate_gemini(prompt, GENERAL_SYSTEM_PROMPT)
        yield result


# ============================================================
# GROQ STREAMING
# ============================================================
async def _stream_groq(prompt: str, system_prompt: str):
    try:
        from groq import Groq
        client = Groq(api_key=settings.groq_api_key)
        logger.info(f"Streaming from Groq: {settings.llm_api_model}")

        def _run():
            return client.chat.completions.create(
                model=settings.llm_api_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.7,
                max_tokens=2048,
                stream=True
            )

        stream = await asyncio.to_thread(_run)

        for chunk in stream:
            token = chunk.choices[0].delta.content
            if token:
                yield token

    except Exception as e:
        logger.error(f"Groq streaming failed: {e}")
        yield f"Error: {str(e)}"


# ============================================================
# GROQ NON-STREAMING
# ============================================================
async def _generate_groq(prompt: str, system_prompt: str) -> str:
    try:
        from groq import Groq
        client = Groq(api_key=settings.groq_api_key)

        response = await asyncio.to_thread(
            client.chat.completions.create,
            model=settings.llm_api_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ],
            temperature=0.7,
            max_tokens=2048,
            stream=False
        )
        return response.choices[0].message.content.strip()

    except Exception as e:
        logger.error(f"Groq generation failed: {e}")
        return f"Error: {str(e)}"


# ============================================================
# GEMINI STREAMING
# ============================================================
async def _stream_gemini(prompt: str, system_prompt: str):
    try:
        from google import genai
        from google.genai import types
        client = genai.Client(api_key=settings.gemini_api_key)
        logger.info(f"Streaming from Gemini: {settings.llm_api_model}")

        def _run_stream():
            return client.models.generate_content_stream(
                model=settings.llm_api_model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=0.7,
                    max_output_tokens=2048,
                    top_p=0.9,
                )
            )

        stream = await asyncio.to_thread(_run_stream)
        for chunk in stream:
            if chunk.text:
                yield chunk.text

    except Exception as e:
        if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
            logger.warning("Gemini quota hit — falling back to Groq")
            async for token in _stream_groq(prompt, system_prompt):
                yield token
        else:
            yield f"Error: {str(e)}"


# ============================================================
# GEMINI NON-STREAMING
# ============================================================
async def _generate_gemini(prompt: str, system_prompt: str) -> str:
    try:
        from google import genai
        from google.genai import types
        client = genai.Client(api_key=settings.gemini_api_key)
        response = await asyncio.to_thread(
            client.models.generate_content,
            model=settings.llm_api_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.7,
                max_output_tokens=2048,
            )
        )
        return response.text.strip()
    except Exception as e:
        logger.error(f"Gemini generation failed: {e}")
        return f"Error: {str(e)}"


# ============================================================
# CLASSIFY INTENT
# ============================================================
async def classify_intent(query: str) -> str:
    from orchestration.intent_router import _keyword_classify
    return _keyword_classify(query)


# ============================================================
# SUMMARIZE
# ============================================================
async def summarize_document(content: str, file_name: str = None, max_length: int = 300) -> str:
    try:
        prompt = f"Summarize '{file_name}' in {max_length} words:\n{content[:10000]}"
        provider = _get_provider()
        if provider == "groq":
            return await _generate_groq(prompt, "You are a document summarizer.")
        return await _generate_gemini(prompt, "You are a document summarizer.")
    except Exception as e:
        return ""


# ============================================================
# EXTRACT METADATA
# ============================================================
async def extract_document_metadata(content: str, file_name: str) -> dict:
    try:
        import json
        prompt = (
            f"Extract metadata from '{file_name}'. "
            f"Return ONLY valid JSON with title, topics(list), summary:\n{content[:5000]}"
        )
        provider = _get_provider()
        if provider == "groq":
            raw = await _generate_groq(prompt, "Return only valid JSON, no markdown.")
        else:
            raw = await _generate_gemini(prompt, "Return only valid JSON, no markdown.")
        raw = raw.replace("```json", "").replace("```", "").strip()
        return json.loads(raw)
    except Exception as e:
        return {}


# ============================================================
# PROMPT BUILDERS
# ============================================================
def _build_rag_prompt(query, context, chat_history=None, past_context=None):
    parts = []
    if context and context.strip():
        parts.append(f"DOCUMENT CONTEXT (use this to answer):\n{context}")
    parts.append(f"QUESTION: {query}")
    parts.append("ANSWER (be specific, use exact values from context):")
    return "\n\n".join(parts)          


def _build_general_prompt(query, chat_history=None, past_context=None):
    parts = []
    if past_context:
        parts.append(f"PAST CONTEXT:\n{past_context}")
    if chat_history:
        h = "\n".join(
            f"{m['role'].upper()}: {m['content']}"
            for m in chat_history[-10:]
            if m.get('content')
        )
        if h:
            parts.append(f"CONVERSATION:\n{h}")
    parts.append(f"USER: {query}\nASSISTANT:")
    return "\n\n".join(parts)


# ============================================================
# HEALTH CHECK
# ============================================================
async def check_gemini_health() -> dict:
    try:
        provider = _get_provider()
        if provider == "groq":
            from groq import Groq
            if not settings.groq_api_key:
                return {"available": False, "error": "No Groq API key"}
            return {"available": True, "model": settings.llm_api_model, "provider": "groq"}
        else:
            from google import genai
            if not settings.gemini_api_key:
                return {"available": False, "error": "No Gemini API key"}
            return {"available": True, "model": settings.llm_api_model, "provider": "gemini"}
    except Exception as e:
        return {"available": False, "error": str(e)}