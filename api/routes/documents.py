from fastapi import APIRouter, HTTPException
from utils.logger import get_logger
from api.schemas.response import DocumentResponse, DeleteResponse

logger = get_logger(__name__)
router = APIRouter()


@router.get("/documents")
async def list_documents():
    """
    Lists all ingested documents.
    Returns document level metadata.
    """
    from vectordb.searcher import list_documents as _list

    try:
        documents = await _list()
        return {
            "documents": documents,
            "count":     len(documents)
        }
    except Exception as e:
        logger.error(f"List documents failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/document/{file_hash}")
async def get_document(file_hash: str):
    """
    Returns metadata for a specific document.
    """
    from vectordb.searcher import list_documents as _list

    try:
        documents = await _list()
        doc = next(
            (d for d in documents if d.get("file_hash") == file_hash),
            None
        )
        if not doc:
            raise HTTPException(
                status_code=404,
                detail=f"Document not found: {file_hash}"
            )
        return doc
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Get document failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/document/{file_hash}", response_model=DeleteResponse)
async def delete_document(file_hash: str):
    from orchestration.rag_pipeline import delete_document as _delete
    try:
        result = await _delete(file_hash)
        return DeleteResponse(
            success=True,
            file_hash=file_hash,
            chunks_deleted=result.get("chunks_deleted", 0),
            error=None          # ← add this missing field
        )
    except Exception as e:
        logger.error(f"Delete document failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/documents/search/pages")
async def search_pages(
    query:     str,
    file_name: str = None,
    top_k:     int = 5
):
    """
    Searches page summaries.
    Returns which pages are most relevant to query.
    """
    from vectordb.searcher import search_pages as _search

    try:
        pages = await _search(
            query=query,
            file_name=file_name,
            top_k=top_k
        )
        return {"pages": pages, "count": len(pages)}
    except Exception as e:
        logger.error(f"Page search failed: {e}")





        
#         raise HTTPException(status_code=500, detail=str(e))
# ```

# ---

# ## Key Things to Understand
# ```
# lifespan context manager    →  replaces deprecated @app.on_event
#                                 startup runs before first request
#                                 shutdown runs on ctrl+c / server stop

# StreamingResponse           →  FastAPI native streaming
#                                 wraps our async generator
#                                 client receives tokens as they arrive

# X-Intent / X-Pipeline      →  custom headers on streaming response
#                                 Streamlit reads these
#                                 knows if response is RAG or general

# /query/stream vs /query     →  two endpoints same logic
#                                 stream=True  → tokens in real time
#                                 stream=False → wait for full response
#                                 Streamlit uses stream endpoint

# prefix="/api"               →  all routes under /api/
#                                 /api/upload
#                                 /api/query
#                                 /api/chat/new
#                                 /api/documents

# allow_origins=["*"]         →  open CORS for development
#                                 tighten to specific origins in prod
#                                 Streamlit needs CORS to call FastAPI
# ```

# ---

# ## API Layer — Complete
# ```
# api/app.py                  ✅
# api/schemas/request.py      ✅
# api/schemas/response.py     ✅
# api/routes/upload.py        ✅
# api/routes/query.py         ✅
# api/routes/chat.py          ✅
# api/routes/documents.py     ✅