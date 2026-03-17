import asyncio
from pathlib import Path
from utils.logger import get_logger
from ingestion.router import build_chunk

logger = get_logger(__name__)


# ============================================================
# MAIN TEXT PARSER — .txt and .md files
# ============================================================
async def parse_text(
    file_path: Path,
    file_metadata: dict
) -> list[dict]:
    """
    Handles plain text and markdown files.
    Markdown — extracts headings hierarchy + content blocks
    Plain text — splits by paragraphs
    """
    logger.info(f"Parsing text file: {file_path.name}")

    try:
        file_type = file_metadata.get("file_extension", "").lower()

        if file_type == ".md":
            chunks = await asyncio.to_thread(
                _parse_markdown, file_path, file_metadata
            )
        else:
            chunks = await asyncio.to_thread(
                _parse_plain_text, file_path, file_metadata
            )

        logger.info(f"Parsed {len(chunks)} chunks from {file_path.name}")
        return chunks

    except Exception as e:
        logger.error(f"Text parsing failed for {file_path.name}: {e}")
        return []


# ============================================================
# MARKDOWN PARSER
# ============================================================
def _parse_markdown(
    file_path: Path,
    file_metadata: dict
) -> list[dict]:
    """
    Parses markdown files with heading hierarchy awareness.
    Extracts: H1/H2/H3 headings, paragraphs, code blocks, tables.
    """
    content = _read_file_safe(file_path)
    if not content:
        return []

    lines = content.split("\n")
    chunks = []
    chunk_index = 0

    current_h1 = None
    current_h2 = None
    current_h3 = None

    current_block = []
    current_block_type = "text"
    in_code_block = False

    def flush_block():
        """Saves accumulated lines as a chunk."""
        nonlocal chunk_index
        block_text = "\n".join(current_block).strip()

        if not block_text or len(block_text) < 20:
            current_block.clear()
            return

        chunks.append(build_chunk(
            content       = block_text,
            file_metadata = file_metadata,
            chunk_index   = chunk_index,
            chunk_type    = current_block_type,
            section_h1    = current_h1,
            section_h2    = current_h2,
            section_h3    = current_h3,
        ))
        chunk_index += 1
        current_block.clear()

    for line in lines:
        stripped = line.strip()

        # --- Code block toggle ---
        if stripped.startswith("```"):
            if in_code_block:
                current_block.append(line)
                in_code_block = False
                flush_block()
                current_block_type = "text"
            else:
                flush_block()
                in_code_block = True
                current_block_type = "text"
                current_block.append(line)
            continue

        if in_code_block:
            current_block.append(line)
            continue

        # --- Headings ---
        if stripped.startswith("# ") and not stripped.startswith("## "):
            flush_block()
            current_h1 = stripped.lstrip("# ").strip()
            current_h2 = None
            current_h3 = None
            chunks.append(build_chunk(
                content       = current_h1,
                file_metadata = file_metadata,
                chunk_index   = chunk_index,
                chunk_type    = "heading",
                section_h1    = current_h1,
            ))
            chunk_index += 1

        elif stripped.startswith("## ") and not stripped.startswith("### "):
            flush_block()
            current_h2 = stripped.lstrip("# ").strip()
            current_h3 = None
            chunks.append(build_chunk(
                content       = current_h2,
                file_metadata = file_metadata,
                chunk_index   = chunk_index,
                chunk_type    = "heading",
                section_h1    = current_h1,
                section_h2    = current_h2,
            ))
            chunk_index += 1

        elif stripped.startswith("### "):
            flush_block()
            current_h3 = stripped.lstrip("# ").strip()
            chunks.append(build_chunk(
                content       = current_h3,
                file_metadata = file_metadata,
                chunk_index   = chunk_index,
                chunk_type    = "heading",
                section_h1    = current_h1,
                section_h2    = current_h2,
                section_h3    = current_h3,
            ))
            chunk_index += 1

        # --- Markdown tables ---
        elif stripped.startswith("|"):
            current_block_type = "table"
            current_block.append(line)

        # --- Empty line = paragraph break ---
        elif stripped == "":
            if current_block:
                flush_block()
                current_block_type = "text"

        # --- Regular text ---
        else:
            # If switching from table to text — flush first
            if current_block_type == "table" and current_block:
                flush_block()
                current_block_type = "text"
            current_block.append(line)

    # Flush any remaining content
    flush_block()

    # Update metadata
    file_metadata["total_chunks"] = chunk_index
    file_metadata["has_tables"] = any(
        c["chunk_type"] == "table" for c in chunks
    )

    return chunks


# ============================================================
# PLAIN TEXT PARSER
# ============================================================
def _parse_plain_text(
    file_path: Path,
    file_metadata: dict
) -> list[dict]:
    """
    Parses plain .txt files.
    Splits by double newlines (paragraphs).
    No hierarchy — just clean text chunks.
    """
    content = _read_file_safe(file_path)
    if not content:
        return []

    chunks = []
    chunk_index = 0

    # Split by paragraph breaks
    paragraphs = [
        p.strip()
        for p in content.split("\n\n")
        if p.strip()
    ]

    # Merge tiny paragraphs together
    merged = _merge_short_paragraphs(paragraphs, min_length=100)

    for para in merged:
        if len(para) < 20:
            continue

        chunks.append(build_chunk(
            content       = para,
            file_metadata = file_metadata,
            chunk_index   = chunk_index,
            chunk_type    = "text",
        ))
        chunk_index += 1

    file_metadata["total_chunks"] = chunk_index
    return chunks


# ============================================================
# HELPERS
# ============================================================
def _read_file_safe(file_path: Path) -> str | None:
    """
    Reads text file safely with encoding fallback.
    Tries UTF-8 first then latin-1.
    """
    encodings = ["utf-8", "utf-8-sig", "latin-1", "cp1252"]

    for encoding in encodings:
        try:
            with open(file_path, "r", encoding=encoding) as f:
                content = f.read()
            logger.debug(f"Read file with encoding: {encoding}")
            return content
        except UnicodeDecodeError:
            continue
        except Exception as e:
            logger.error(f"Failed to read file {file_path.name}: {e}")
            return None

    logger.error(f"Could not read {file_path.name} with any encoding")
    return None


def _merge_short_paragraphs(
    paragraphs: list[str],
    min_length: int = 100
) -> list[str]:
    """
    Merges short paragraphs into longer ones.
    Prevents tiny fragments becoming useless chunks.
    Example: a one line paragraph gets merged
    with the next paragraph until min_length is reached.
    """
    merged = []
    buffer = ""

    for para in paragraphs:
        if not buffer:
            buffer = para
        elif len(buffer) < min_length:
            buffer += "\n\n" + para
        else:
            merged.append(buffer)
            buffer = para

    if buffer:
        merged.append(buffer)

    return merged
# ```

# ---

# ## Key Things to Understand
# ```
# flush_block()           →  accumulates lines then saves as chunk
#                            called on every heading or empty line
#                            prevents partial chunks

# in_code_block           →  tracks ``` fences
#                            code blocks stored as single chunk
#                            not split mid-block

# _merge_short_paragraphs →  critical for plain text
#                            "Meeting at 3pm" alone = useless chunk
#                            merged with surrounding context = useful

# markdown tables         →  detected by | at line start
#                            switches block_type to "table"
#                            flushed as table chunk automatically

# encoding fallback       →  same pattern as csv_parser
#                            txt files from Windows often latin-1
#                            always try utf-8 first
# ```

# ---

# ## Ingestion Layer — Complete

# All five parsers done:
# ```
# ingestion/router.py          ✅
# ingestion/pdf_parser.py      ✅
# ingestion/docx_parser.py     ✅
# ingestion/image_parser.py    ✅
# ingestion/csv_parser.py      ✅
# ingestion/table_extractor.py ✅
# ingestion/text_parser.py     ✅
# ```

# ---

# Next is the **chunking layer**:
# ```
# chunking/hierarchical_chunker.py   ←  next
# chunking/semantic_chunker.py