import asyncio
from utils.logger import get_logger
from config.settings import get_settings

logger = get_logger(__name__)
settings = get_settings()


# ============================================================
# INTENT ROUTER
# First thing called on every query
# Decides: GENERAL / DOCUMENT / MIXED
# Routes to correct pipeline
# Extracts smart filters from query
# ============================================================


# ============================================================
# MAIN ROUTER
# ============================================================
async def route_query(
    query: str,
    session_id: str,
    user_id: str,
    chat_history: list[dict] = None,
    explicit_filters: dict = None
) -> dict:
    """
    Main entry point for every user query.
    Classifies intent → routes to correct pipeline.
    Returns complete response with citations + metadata.
    """
    logger.info(f"Routing query — user: {user_id}, session: {session_id}")
    logger.debug(f"Query: {query[:100]}")

    # Step 1 — get past context from mem0
    past_context = await _get_past_context(
        user_id=user_id,
        query=query
    )

    # Step 2 — classify intent
    intent = await _classify_intent(query)
    logger.info(f"Intent classified: {intent}")

    # Step 3 — route to correct pipeline
    if intent == "GENERAL":
        response = await _handle_general(
            query=query,
            chat_history=chat_history,
            past_context=past_context
        )

    elif intent == "DOCUMENT":
        response = await _handle_document(
            query=query,
            chat_history=chat_history,
            past_context=past_context,
            filters=explicit_filters
        )

    else:   # MIXED
        response = await _handle_mixed(
            query=query,
            chat_history=chat_history,
            past_context=past_context,
            filters=explicit_filters
        )

    # Step 4 — attach routing metadata
    response["intent"]     = intent
    response["session_id"] = session_id
    response["user_id"]    = user_id

    logger.info(
        f"Query routed — intent: {intent}, "
        f"citations: {len(response.get('citations', []))}"
    )

    return response


# ============================================================
# INTENT CLASSIFICATION
# ============================================================
async def _classify_intent(query: str) -> str:
   
        return _keyword_classify(query)




def _keyword_classify(query: str) -> str:
    query_lower = query.lower()

    # DOCUMENT signals — check these first
    document_signals = [
        "in the document", "in the file", "in the report", "in the pdf",
        "uploaded", "according to", "from the", "in the table", "on page",
        "the data shows", "find", "search", "what does it say", "cv", "resume",
        "txt file", "docx", "spreadsheet", "the document", "requirements",
        "summarize", "summary", "list the", "what is in", "what are in",
        "tell me about the", "explain the", "describe the",
        "skills", "experience", "education", "packages", "dependencies",
        "what does", "what is there", "what topics", "content of"
        "listed", "list", "text file", "this file", "the file",
        "what are the", "what is the", "mentioned", "written",
        "contains", "include", "included", "file talking",
        "file is", "file has", "document has", "pdf has",
        "this document", "this pdf", "this txt", "this csv",
        "show me", "give me", "tell me","contact details", "his email", "her email", 
        "his phone", "his mobile", "his number",
        "contact information", "reach him", "reach her","he","she","his","her"
    ]

    # GENERAL signals — only pure chitchat
    general_signals = [
        "hello", "hi", "hey", "how are you", "thank you", "thanks",
        "bye", "good morning", "good night", "who are you", "what can you do"
    ]

    # Check document first
    for signal in document_signals:
        if signal in query_lower:
            return "DOCUMENT"

    # Then general
    for signal in general_signals:
        if signal in query_lower:
            return "GENERAL"

    # Default to DOCUMENT — safer for RAG system
    return "DOCUMENT"


# ============================================================
# HANDLE GENERAL
# ============================================================
async def _handle_general(
    query: str,
    chat_history: list[dict] = None,
    past_context: str = None
) -> dict:
    logger.info("Handling GENERAL query")

    try:
        if settings.llm_mode == "api":
            from llm.api_llm import generate_general_response
        else:
            from llm.local_llm import generate_general_response

        # ← NO await — async generator, not coroutine
        response_stream = generate_general_response(
            query=query,
            chat_history=chat_history,
            past_context=past_context,
            stream=True
        )

        return {
            "stream":    response_stream,
            "citations": [],
            "chunks":    [],
            "context":   "",
            "pipeline":  "general"
        }

    except Exception as e:
        logger.error(f"General handler failed: {e}")
        return _error_response(str(e))



# ============================================================
# HANDLE DOCUMENT
# ============================================================
async def _handle_document(
    query: str,
    chat_history: list = None,
    past_context: str = None,
    filters: dict = None
) -> dict:
    logger.info("Handling DOCUMENT query")
    try:
        from ingestion.csv_executor import is_aggregation_query, execute_csv_query

        if is_aggregation_query(query):
            logger.info("Aggregation query detected — trying CSV direct execution")
            csv_result = await execute_csv_query(query)
            if csv_result:
        # Check if result is meaningful
        # If basic stats returned for specific query — fall through to RAG
                 if "Basic Statistics" in csv_result and any(
                     w in query.lower() for w in ["what is", "find", "show", "get"]
                     ):
                        logger.info("Generic stats returned — falling through to RAG")
                 else:
                        logger.info("CSV direct execution succeeded")
                        async def _csv_stream():
                          yield csv_result
                        return {
                            "stream": _csv_stream(),
                            "citations": [],
                            "chunks": [],
                            "context": csv_result,
                            "pipeline": "csv_direct"
            }
            

        from retrieval.small_to_big import run_retrieval_pipeline
        from vectordb.searcher import _search_contact_info

        retrieval_result = await run_retrieval_pipeline(
            query=query,
            filters=filters,
            max_context_tokens=12000
        )

        context = retrieval_result.get("context", "")
        citations = retrieval_result.get("citations", [])
        chunks = retrieval_result.get("chunks", [])

        # Force inject contact info if query asks for it
        query_lower = query.lower()
        if any(w in query_lower for w in [
            "email", "phone", "mobile", "contact",
            "gmail", "number", "linkedin", "mail"
        ]):
            contact_chunks = await _search_contact_info(filters)
            if contact_chunks:
                contact_context = "\n\n".join([
                    f"[CONTACT INFO — {c.get('file_name', '')}]\n{c.get('content', '')}"
                    for c in contact_chunks[:3]
                ])
                # Prepend contact info to context
                context = contact_context + "\n\n---\n\n" + context
                logger.info(f"Injected {len(contact_chunks)} contact chunks")

        # Debug
        logger.info(f"=== DEBUG CONTEXT ===")
        logger.info(f"Query: {query}")
        logger.info(f"Context length: {len(context)} chars")
        logger.info(f"Context preview:\n{context[:500]}")
        logger.info(f"Citations: {[c.get('file_name') for c in citations]}")
        logger.info(f"Chunks found: {len(chunks)}")
        logger.info(f"=== END DEBUG ===")

        if settings.llm_mode == "api":
            from llm.api_llm import generate_rag_response
        else:
            from llm.local_llm import generate_rag_response

        return {
            "stream": generate_rag_response(
                query=query,
                context=context,
                chat_history=chat_history,
                past_context=past_context,
                stream=True
            ),
            "citations": citations,
            "chunks": chunks,
            "context": context,
            "pipeline": "document"
        }

    except Exception as e:
        logger.error(f"Document handler failed: {e}")
        return _error_response(str(e))

# ============================================================
# HANDLE MIXED
# ============================================================
async def _handle_mixed(
    query: str,
    chat_history: list[dict] = None,
    past_context: str = None,
    filters: dict = None
) -> dict:
    """
    Handles mixed queries — general question + document context.
    Runs RAG pipeline but allows LLM to use general knowledge too.
    """
    logger.info("Handling MIXED query")

    # Run document pipeline first
    doc_response = await _handle_document(
        query=query,
        chat_history=chat_history,
        past_context=past_context,
        filters=filters
    )

    # Mark as mixed pipeline
    doc_response["pipeline"] = "mixed"
    return doc_response


# ============================================================
# PAST CONTEXT — from mem0
# ============================================================
async def _get_past_context(
    user_id: str,
    query: str
) -> str:
    
        return ""

# ============================================================
# INJECT VISION DESCRIPTIONS INTO CONTEXT
# ============================================================
def _inject_vision_descriptions(
    context: str,
    image_chunks: list[dict]
) -> str:
    """
    Replaces [IMAGE OCR] sections in context
    with full vision descriptions from Moondream/Gemini.
    """
    updated_context = context

    for chunk in image_chunks:
        vision_desc = chunk.get("vision_description", "")
        chunk_id    = chunk.get("chunk_id", "")

        if not vision_desc:
            continue

        # Find and replace image placeholder in context
        image_marker = f"[IMAGE OCR"
        if image_marker in updated_context:
            # Append vision description after OCR section
            vision_addition = (
                f"\n[VISION ANALYSIS — {chunk.get('file_name', 'image')}]\n"
                f"{vision_desc}"
            )
            updated_context += vision_addition

    return updated_context


# ============================================================
# STORE CONVERSATION — after response complete
# ============================================================
async def store_conversation(
    session_id: str,
    user_id: str,
    user_message: str,
    assistant_message: str
) -> None:
    """
    Stores conversation turn in mem0.
    Called after streaming response is complete.
    """
    try:
        from memory.mem0_client import store_message

        store_message(
            session_id=session_id,
            user_id=user_id,
            user_message=user_message,
            assistant_message=assistant_message
        )
        logger.debug(f"Conversation stored — session: {session_id}")

    except Exception as e:
        logger.error(f"Failed to store conversation: {e}")


# ============================================================
# ERROR RESPONSE
# ============================================================
def _error_response(error: str) -> dict:
    """
    Returns error response in standard format.
    """
    async def _error_stream():
        yield f"I encountered an error: {error}"

    return {
        "stream":    _error_stream(),
        "citations": [],
        "chunks":    [],
        "context":   "",
        "pipeline":  "error",
        "error":     error
    }




    # this is the end hold your br