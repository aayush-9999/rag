import asyncio
from pathlib import Path
from utils.logger import get_logger
from ingestion.router import build_chunk

logger = get_logger(__name__)


# ============================================================
# MAIN TABLE EXTRACTOR
# Camelot primary, pdfplumber fallback
# Used specifically for complex tables inside PDFs
# Called by pdf_parser when tables need deeper extraction
# ============================================================
async def extract_tables_from_pdf(
    file_path: Path,
    file_metadata: dict,
    chunk_index_start: int = 0
) -> list[dict]:
    """
    Extracts complex tables from PDF files.
    Camelot primary — two modes (lattice + stream)
    pdfplumber fallback — for tables Camelot misses
    """
    logger.info(f"Extracting tables from: {file_path.name}")

    chunks = []

    try:
        camelot_chunks = await asyncio.to_thread(
            _extract_with_camelot,
            file_path,
            file_metadata,
            chunk_index_start
        )
        if camelot_chunks:
            logger.info(f"Camelot extracted {len(camelot_chunks)} tables")
            chunks.extend(camelot_chunks)
    except Exception as e:
        logger.warning(f"Camelot failed: {e} — trying pdfplumber")

    # pdfplumber as fallback or supplement
    try:
        plumber_chunks = await asyncio.to_thread(
            _extract_with_pdfplumber,
            file_path,
            file_metadata,
            chunk_index_start + len(chunks)
        )
        if plumber_chunks:
            # Deduplicate — avoid same table twice
            plumber_chunks = _deduplicate_tables(chunks, plumber_chunks)
            logger.info(f"pdfplumber added {len(plumber_chunks)} additional tables")
            chunks.extend(plumber_chunks)
    except Exception as e:
        logger.error(f"pdfplumber also failed: {e}")

    logger.info(f"Total tables extracted: {len(chunks)}")
    return chunks


# ============================================================
# CAMELOT — PRIMARY
# ============================================================
def _extract_with_camelot(
    file_path: Path,
    file_metadata: dict,
    chunk_index_start: int
) -> list[dict]:
    """
    Camelot extracts tables in two modes:
    lattice — tables with visible borders/lines
    stream  — tables with whitespace alignment (no borders)
    Tries lattice first, then stream.
    """
    import camelot

    chunks = []
    chunk_index = chunk_index_start

    # --- Lattice mode — bordered tables ---
    lattice_tables = []
    try:
        lattice_tables = camelot.read_pdf(
            str(file_path),
            flavor="lattice",    # bordered tables
            pages="all",
            suppress_stdout=True
        )
        logger.info(f"Camelot lattice found {len(lattice_tables)} tables")
    except Exception as e:
        logger.warning(f"Camelot lattice failed: {e}")

    for table in lattice_tables:
        chunk = _camelot_table_to_chunk(
            table=table,
            file_metadata=file_metadata,
            chunk_index=chunk_index,
            mode="lattice"
        )
        if chunk:
            chunks.append(chunk)
            chunk_index += 1

    # --- Stream mode — borderless tables ---
    stream_tables = []
    try:
        stream_tables = camelot.read_pdf(
            str(file_path),
            flavor="stream",     # whitespace aligned tables
            pages="all",
            suppress_stdout=True
        )
        logger.info(f"Camelot stream found {len(stream_tables)} tables")
    except Exception as e:
        logger.warning(f"Camelot stream failed: {e}")

    for table in stream_tables:
        chunk = _camelot_table_to_chunk(
            table=table,
            file_metadata=file_metadata,
            chunk_index=chunk_index,
            mode="stream"
        )
        if chunk:
            chunks.append(chunk)
            chunk_index += 1

    return chunks


def _camelot_table_to_chunk(
    table,
    file_metadata: dict,
    chunk_index: int,
    mode: str
) -> dict | None:
    """
    Converts a Camelot table object to a chunk dict.
    """
    try:
        df = table.df

        if df.empty:
            return None

        # Use first row as header if it looks like one
        if _looks_like_header(df.iloc[0].tolist()):
            df.columns = df.iloc[0]
            df = df[1:].reset_index(drop=True)

        # Clean
        df = df.fillna("").astype(str)
        df = df[~(df == "").all(axis=1)]  # drop all-empty rows

        if df.empty:
            return None

        markdown_table = df.to_markdown(index=False)
        if not markdown_table or len(markdown_table.strip()) < 10:
            return None

        # Camelot gives accuracy score — log low accuracy tables
        accuracy = getattr(table, "accuracy", 100)
        if accuracy < 50:
            logger.warning(
                f"Low accuracy table (score={accuracy}) on page {table.page}"
            )

        table_id = (
            f"table_{file_metadata['file_hash'][:8]}"
            f"_p{table.page}_{chunk_index}"
        )

        return build_chunk(
            content       = markdown_table,
            file_metadata = file_metadata,
            chunk_index   = chunk_index,
            chunk_type    = "table",
            page_number   = int(table.page),
            table_id      = table_id,
            extra         = {
                "extraction_method": f"camelot_{mode}",
                "accuracy_score":    accuracy,
                "row_count":         len(df),
                "col_count":         len(df.columns),
                "column_names":      list(df.columns),
            }
        )

    except Exception as e:
        logger.error(f"Failed to convert camelot table to chunk: {e}")
        return None


# ============================================================
# PDFPLUMBER — FALLBACK
# ============================================================
def _extract_with_pdfplumber(
    file_path: Path,
    file_metadata: dict,
    chunk_index_start: int
) -> list[dict]:
    """
    pdfplumber fallback for tables Camelot misses.
    Good for complex merged cells and nested tables.
    """
    import pdfplumber

    chunks = []
    chunk_index = chunk_index_start

    with pdfplumber.open(str(file_path)) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            try:
                tables = page.extract_tables()
                if not tables:
                    continue

                for table in tables:
                    if not table or len(table) < 2:
                        continue

                    chunk = _plumber_table_to_chunk(
                        table=table,
                        page_num=page_num,
                        file_metadata=file_metadata,
                        chunk_index=chunk_index
                    )

                    if chunk:
                        chunks.append(chunk)
                        chunk_index += 1

            except Exception as e:
                logger.warning(f"pdfplumber failed on page {page_num}: {e}")
                continue

    return chunks


def _plumber_table_to_chunk(
    table: list,
    page_num: int,
    file_metadata: dict,
    chunk_index: int
) -> dict | None:
    """
    Converts pdfplumber raw table (list of lists) to chunk dict.
    """
    try:
        import pandas as pd

        # First row as header
        headers = [str(h).strip() if h else f"col_{i}"
                   for i, h in enumerate(table[0])]
        rows = table[1:]

        if not rows:
            return None

        df = pd.DataFrame(rows, columns=headers)
        df = df.fillna("").astype(str)
        df = df[~(df == "").all(axis=1)]

        if df.empty:
            return None

        markdown_table = df.to_markdown(index=False)
        if not markdown_table or len(markdown_table.strip()) < 10:
            return None

        table_id = (
            f"table_{file_metadata['file_hash'][:8]}"
            f"_p{page_num}_{chunk_index}"
        )

        return build_chunk(
            content       = markdown_table,
            file_metadata = file_metadata,
            chunk_index   = chunk_index,
            chunk_type    = "table",
            page_number   = page_num,
            table_id      = table_id,
            extra         = {
                "extraction_method": "pdfplumber",
                "row_count":         len(df),
                "col_count":         len(df.columns),
                "column_names":      list(df.columns),
            }
        )

    except Exception as e:
        logger.error(f"Failed to convert pdfplumber table to chunk: {e}")
        return None


# ============================================================
# HELPERS
# ============================================================
def _looks_like_header(row: list) -> bool:
    """
    Checks if first row looks like a header row.
    Headers are usually strings, not numbers.
    """
    if not row:
        return False

    string_count = sum(
        1 for cell in row
        if cell and not str(cell).strip().replace(".", "").isdigit()
    )
    return string_count > len(row) / 2


def _deduplicate_tables(
    existing_chunks: list[dict],
    new_chunks: list[dict],
    similarity_threshold: int = 50
) -> list[dict]:
    """
    Removes duplicate tables between Camelot and pdfplumber results.
    Compares content length as quick dedup — same table = similar length.
    """
    if not existing_chunks:
        return new_chunks

    existing_lengths = {
        len(c["content"])
        for c in existing_chunks
        if c.get("chunk_type") == "table"
    }

    unique_chunks = []
    for chunk in new_chunks:
        content_len = len(chunk["content"])
        # Check if any existing table has similar content length
        is_duplicate = any(
            abs(content_len - ex_len) < similarity_threshold
            for ex_len in existing_lengths
        )
        if not is_duplicate:
            unique_chunks.append(chunk)

    return unique_chunks