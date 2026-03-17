import shutil
from pathlib import Path
from utils.logger import get_logger
from utils.file_utils import (
    get_file_type,
    get_file_metadata,
    is_supported,
    is_within_size_limit,
    sanitize_filename
)
from config.settings import get_settings

logger = get_logger(__name__)
settings = get_settings()


# ============================================================
# MAIN ROUTER — entry point for all file ingestion
# ============================================================
async def route_file(file_path: str | Path) -> dict:
    """
    Receives any uploaded file.
    Validates, extracts metadata, routes to correct parser.
    Returns structured output with chunks + metadata.
    """
    path = Path(file_path)
    logger.info(f"Routing file: {path.name}")

    # --- Step 1: Validate ---
    if not path.exists():
        logger.error(f"File not found: {path}")
        return {"success": False, "error": "File not found"}

    if not is_supported(path):
        logger.warning(f"Unsupported file type: {path.suffix}")
        return {"success": False, "error": f"Unsupported file type: {path.suffix}"}

    if not is_within_size_limit(path, max_size_mb=50.0):
        return {"success": False, "error": "File exceeds 50MB limit"}

    # --- Step 2: Extract file metadata ---
    file_metadata = get_file_metadata(path)
    file_type = file_metadata["file_type"]

    # --- Step 3: Save to uploads dir ---
    safe_name = sanitize_filename(path.name)
    upload_path = settings.data_upload_dir / safe_name
    settings.data_upload_dir.mkdir(parents=True, exist_ok=True)

    if path.resolve() != upload_path.resolve():
        shutil.copy2(path, upload_path)
        logger.info(f"Saved to uploads: {upload_path}")

    # --- Step 4: Route to correct parser ---
    try:
        chunks = await _parse(file_type, upload_path, file_metadata)
    except Exception as e:
        logger.error(f"Parsing failed for {path.name}: {e}")
        return {"success": False, "error": str(e)}

    if not chunks:
        logger.warning(f"No chunks extracted from: {path.name}")
        return {"success": False, "error": "No content extracted"}

    logger.info(f"Successfully parsed {path.name} → {len(chunks)} chunks")

    return {
        "success":       True,
        "file_metadata": file_metadata,
        "file_type":     file_type,
        "chunks":        chunks,
        "chunk_count":   len(chunks)
    }


# ============================================================
# INTERNAL — routes to correct parser based on file type
# ============================================================
async def _parse(
    file_type: str,
    file_path: Path,
    file_metadata: dict
) -> list[dict]:
    """
    Calls the correct parser based on file type.
    Each parser returns list of chunk dicts.
    """

    if file_type == "pdf":
        from ingestion.pdf_parser import parse_pdf
        return await parse_pdf(file_path, file_metadata)

    elif file_type == "docx":
        from ingestion.docx_parser import parse_docx
        return await parse_docx(file_path, file_metadata)

    elif file_type == "image":
        from ingestion.image_parser import parse_image
        return await parse_image(file_path, file_metadata)

    elif file_type in ("csv", "excel"):
        from ingestion.csv_parser import parse_tabular
        return await parse_tabular(file_path, file_metadata)

    elif file_type == "text":
        from ingestion.text_parser import parse_text
        return await parse_text(file_path, file_metadata)

    else:
        logger.error(f"No parser found for file type: {file_type}")
        return []


# ============================================================
# CHUNK STRUCTURE — every parser must return this format
# ============================================================
def build_chunk(
    content:       str,
    file_metadata: dict,
    chunk_index:   int,
    chunk_type:    str = "text",        # text / table / image / heading
    page_number:   int = None,
    page_range:    list = None,
    section_h1:    str = None,
    section_h2:    str = None,
    section_h3:    str = None,
    parent_chunk_id: str = None,
    table_id:      str = None,
    image_id:      str = None,
    extra:         dict = None
) -> dict:
    """
    Standard chunk format — every parser uses this.
    Ensures consistent metadata across all file types.
    This is what gets stored in Qdrant payload.
    """
    return {
        # Content
        "content":    content,
        "chunk_type": chunk_type,
        "chunk_index": chunk_index,

        # File level metadata — from file_utils
        "file_name":       file_metadata.get("file_name"),
        "file_type":       file_metadata.get("file_type"),
        "file_size_kb":    file_metadata.get("file_size_kb"),
        "file_hash":       file_metadata.get("file_hash"),
        "upload_timestamp": file_metadata.get("upload_timestamp"),

        # Location
        "page_number": page_number,
        "page_range":  page_range,

        # Hierarchy
        "section_h1":      section_h1,
        "section_h2":      section_h2,
        "section_h3":      section_h3,
        "parent_chunk_id": parent_chunk_id,

        # Type specific
        "table_id": table_id,
        "image_id": image_id,

        # Content stats
        "char_count":  len(content),
        "has_numbers": any(c.isdigit() for c in content),

        # Extra — parser specific metadata
        **(extra or {})
    }