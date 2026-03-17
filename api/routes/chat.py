from fastapi import APIRouter, HTTPException
from utils.logger import get_logger
from api.schemas.request import NewChatRequest
from api.schemas.response import NewChatResponse

logger = get_logger(__name__)
router = APIRouter()


@router.post("/chat/new", response_model=NewChatResponse)
async def new_chat(request: NewChatRequest):
    """
    Creates a new chat session.
    Returns fresh session_id.
    """
    from orchestration.conversation_pipeline import create_new_chat

    try:
        result = create_new_chat(user_id=request.user_id)
        return NewChatResponse(**result)
    except Exception as e:
        logger.error(f"New chat failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/chat/history/{session_id}")
async def get_history(
    session_id: str,
    user_id:    str = "default_user"
):
    """
    Returns chat history for a session.
    Used to restore conversation on page refresh.
    """
    from orchestration.conversation_pipeline import get_session_history

    try:
        history = await get_session_history(
            session_id=session_id,
            user_id=user_id
        )
        return {"session_id": session_id, "history": history}
    except Exception as e:
        logger.error(f"Get history failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/chat/memory/{user_id}")
async def clear_memory(user_id: str):
    """
    Clears all memory for a user.
    Irreversible — use carefully.
    """
    from orchestration.conversation_pipeline import clear_session

    try:
        result = await clear_session(user_id=user_id)
        return result
    except Exception as e:
        logger.error(f"Clear memory failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))