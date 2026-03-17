from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from utils.logger import get_logger
from api.schemas.request import QueryRequest
from api.schemas.response import QueryResponse

logger = get_logger(__name__)
router = APIRouter()


@router.post("/query/stream")
async def query_stream(request: QueryRequest):
    """
    Streaming RAG query endpoint.
    Returns tokens as server-sent events.
    Citations returned in headers.
    """
    from orchestration.conversation_pipeline import process_query

    try:
        result = await process_query(
            query=request.query,
            session_id=request.session_id,
            user_id=request.user_id,
            explicit_filters=request.filters,
            stream=True
        )

        return StreamingResponse(
            result["stream"],
            media_type="text/plain",
            headers={
                "X-Intent":    result.get("intent", ""),
                "X-Pipeline":  result.get("pipeline", ""),
                "X-Session":   result.get("session_id", ""),
            }
        )

    except Exception as e:
        logger.error(f"Stream query failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """
    Non-streaming RAG query endpoint.
    Returns complete response with citations.
    """
    from orchestration.conversation_pipeline import (
        process_query,
        format_response
    )

    try:
        result = await process_query(
            query=request.query,
            session_id=request.session_id,
            user_id=request.user_id,
            explicit_filters=request.filters,
            stream=False
        )

        formatted = format_response(
            response=result.get("response", ""),
            citations=result.get("citations", []),
            intent=result.get("intent", ""),
            pipeline=result.get("pipeline", "")
        )

        return QueryResponse(
            response=formatted["response"],
            citations=result.get("citations", []),
            intent=result.get("intent", ""),
            pipeline=result.get("pipeline", ""),
            session_id=result.get("session_id", "")
        )

    except Exception as e:
        logger.error(f"Query failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))