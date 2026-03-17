import hashlib
from pathlib import Path
from datetime import datetime
from utils.logger import get_logger

logger = get_logger(__name__)

# ============================================================
# SUPPORTED FILE TYPES
# ============================================================
SUPPORTED_EXTENSIONS = {
    "pdf":   [".pdf"],
    "docx":  [".docx", ".doc"],
    "image": [".png", ".jpg", ".jpeg", ".tiff", ".bmp", ".webp"],
    "csv":   [".csv"],
    "excel": [".xlsx", ".xls"],
    "text":  [".txt", ".md"],
}

# Flat lookup — extension → type
EXTENSION_MAP = {
    ext: file_type
    for file_type, extensions in SUPPORTED_EXTENSIONS.items()
    for ext in extensions
}


# ============================================================
# FILE TYPE DETECTION
# ============================================================
def get_file_type(file_path: str | Path) -> str:
    """
    Returns file type string based on extension.
    Returns 'unsupported' if not in supported list.
    """
    ext = Path(file_path).suffix.lower()
    file_type = EXTENSION_MAP.get(ext, "unsupported")
    logger.debug(f"Detected file type: {file_type} for {file_path}")
    return file_type


def is_supported(file_path: str | Path) -> bool:
    """
    Returns True if file type is supported.
    """
    return get_file_type(file_path) != "unsupported"


# ============================================================
# FILE METADATA
# ============================================================
def get_file_metadata(file_path: str | Path) -> dict:
    """
    Extracts file level metadata.
    Returns dict with name, size, type, hash, upload time.
    """
    path = Path(file_path)

    if not path.exists():
        logger.error(f"File not found: {file_path}")
        return {}

    try:
        stat = path.stat()

        metadata = {
            # Identity
            "file_name":      path.name,
            "file_stem":      path.stem,
            "file_extension": path.suffix.lower(),
            "file_type":      get_file_type(path),

            # Size
            "file_size_bytes": stat.st_size,
            "file_size_kb":    round(stat.st_size / 1024, 2),
            "file_size_mb":    round(stat.st_size / (1024 * 1024), 2),

            # Time
            "upload_timestamp": datetime.utcnow().isoformat(),
            "modified_timestamp": datetime.fromtimestamp(
                stat.st_mtime
            ).isoformat(),

            # Unique ID — hash of file content
            "file_hash": get_file_hash(path),

            # Full path
            "file_path": str(path.resolve()),
        }

        logger.info(f"Extracted metadata for: {path.name}")
        return metadata

    except Exception as e:
        logger.error(f"Failed to extract metadata for {file_path}: {e}")
        return {}


# ============================================================
# FILE HASH — detect duplicates
# ============================================================
def get_file_hash(file_path: str | Path) -> str:
    """
    Returns MD5 hash of file content.
    Used to detect duplicate uploads.
    """
    path = Path(file_path)
    hasher = hashlib.md5()

    try:
        with open(path, "rb") as f:
            # Read in chunks — handles large files
            for chunk in iter(lambda: f.read(8192), b""):
                hasher.update(chunk)
        return hasher.hexdigest()

    except Exception as e:
        logger.error(f"Failed to hash file {file_path}: {e}")
        return ""


# ============================================================
# FILE SIZE VALIDATION
# ============================================================
def is_within_size_limit(
    file_path: str | Path,
    max_size_mb: float = 50.0
) -> bool:
    """
    Returns True if file is within size limit.
    Default max is 50MB.
    """
    path = Path(file_path)
    size_mb = path.stat().st_size / (1024 * 1024)

    if size_mb > max_size_mb:
        logger.warning(f"File too large: {size_mb:.2f}MB > {max_size_mb}MB limit")
        return False

    return True


# ============================================================
# SAFE FILENAME
# ============================================================
def sanitize_filename(filename: str) -> str:
    """
    Removes unsafe characters from filename.
    Keeps only alphanumeric, dots, dashes, underscores.
    """
    safe = "".join(
        c if c.isalnum() or c in "._-" else "_"
        for c in filename
    )
    logger.debug(f"Sanitized filename: {filename} → {safe}")
    return safe
# ```

# ---

# ## Key Things to Understand
# ```
# get_file_type()       →  ingestion/router.py uses this to decide which parser
# get_file_metadata()   →  stored in Qdrant payload with every chunk — your citation layer
# get_file_hash()       →  prevents duplicate file uploads
# is_within_size_limit  →  validates before processing — catches huge files early
# sanitize_filename()   →  cleans filenames before saving to disk