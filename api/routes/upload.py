import shutil
from pathlib import Path
from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from utils.logger import get_logger
from config.settings import get_settings
from api.schemas.response import UploadResponse

logger   = get_logger(__name__)
settings = get_settings()
router   = APIRouter()


@router.post("/upload", response_model=UploadResponse)
async def upload_file(
    file:            UploadFile = File(...),
    user_id:         str        = Form(default="default_user"),
    enrich_with_llm: bool       = Form(default=False)
):
    """
    Upload and ingest a file into the RAG system.
    Supports: PDF, DOCX, images, CSV, Excel, text, markdown.
    """
    from utils.file_utils import is_supported, is_within_size_limit
    from orchestration.rag_pipeline import ingest_file

    logger.info(f"Upload received: {file.filename}")

    # Validate file type
    if not is_supported(file.filename):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {Path(file.filename).suffix}"
        )

    # Save uploaded file temporarily
    temp_path = settings.data_upload_dir / file.filename
    settings.data_upload_dir.mkdir(parents=True, exist_ok=True)

    try:
        with open(temp_path, "wb") as f:
            content = await file.read()
            f.write(content)

        # Validate size
        if not is_within_size_limit(temp_path, max_size_mb=50.0):
            temp_path.unlink(missing_ok=True)
            raise HTTPException(
                status_code=400,
                detail="File exceeds 50MB limit"
            )

        # Run ingestion pipeline
        result = await ingest_file(
            file_path=temp_path,
            user_id=user_id,
            enrich_with_llm=enrich_with_llm
        )

        return UploadResponse(
            success=result["success"],
            file_name=result["file_name"],
            chunk_count=result.get("chunk_count"),
            indexed=result.get("indexed"),
            file_type=result.get("file_metadata", {}).get("file_type"),
            stages=result.get("stages"),
            error=result.get("error")
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Upload failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))