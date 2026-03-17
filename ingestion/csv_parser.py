import asyncio
from pathlib import Path
from utils.logger import get_logger
from ingestion.router import build_chunk

logger = get_logger(__name__)


# ============================================================
# MAIN TABULAR PARSER — CSV + Excel
# ============================================================
async def parse_tabular(
    file_path: Path,
    file_metadata: dict
) -> list[dict]:
    """
    Handles CSV and Excel files.
    CSV   → pandas read_csv
    Excel → pandas read_excel (all sheets)
    """
    logger.info(f"Parsing tabular file: {file_path.name}")
    file_type = file_metadata.get("file_type")

    try:
        if file_type == "csv":
            chunks = await asyncio.to_thread(
                _parse_csv, file_path, file_metadata
            )
        elif file_type == "excel":
            chunks = await asyncio.to_thread(
                _parse_excel, file_path, file_metadata
            )
        else:
            logger.error(f"Unknown tabular type: {file_type}")
            return []

        logger.info(f"Parsed {len(chunks)} chunks from {file_path.name}")
        return chunks

    except Exception as e:
        logger.error(f"Tabular parsing failed for {file_path.name}: {e}")
        return []


# ============================================================
# CSV PARSER
# ============================================================
def _parse_csv(
    file_path: Path,
    file_metadata: dict
) -> list[dict]:
    """
    Reads CSV file with pandas.
    Splits into chunks by row batches.
    Each chunk = markdown table of N rows.
    """
    import pandas as pd

    # --- Read CSV ---
    df = _read_csv_safe(file_path)
    if df is None or df.empty:
        logger.warning(f"Empty or unreadable CSV: {file_path.name}")
        return []

    logger.info(f"CSV loaded: {len(df)} rows x {len(df.columns)} cols")

    chunks = []
    chunk_index = 0

    # --- Metadata summary chunk ---
    summary = _build_summary(df, file_path.name)
    chunks.append(build_chunk(
        content       = summary,
        file_metadata = file_metadata,
        chunk_index   = chunk_index,
        chunk_type    = "text",
        extra         = {
            "is_summary":   True,
            "total_rows":   len(df),
            "total_cols":   len(df.columns),
            "column_names": list(df.columns),
        }
    ))
    chunk_index += 1

    # --- Row batch chunks ---
    batch_size = 50   # 50 rows per chunk — balance between context and size
    for start in range(0, len(df), batch_size):
        end = min(start + batch_size, len(df))
        batch = df.iloc[start:end]

        # Convert to markdown table
        markdown_table = batch.to_markdown(index=False)
        if not markdown_table:
            continue

        chunks.append(build_chunk(
            content       = markdown_table,
            file_metadata = file_metadata,
            chunk_index   = chunk_index,
            chunk_type    = "table",
            extra         = {
                "row_start":    start,
                "row_end":      end,
                "total_rows":   len(df),
                "total_cols":   len(df.columns),
                "column_names": list(df.columns),
                "sheet_name":   None,
            }
        ))
        chunk_index += 1

    # --- Column analysis chunks ---
    col_analysis = _build_column_analysis(df)
    if col_analysis:
        chunks.append(build_chunk(
            content       = col_analysis,
            file_metadata = file_metadata,
            chunk_index   = chunk_index,
            chunk_type    = "text",
            extra         = {
                "is_column_analysis": True,
                "column_names":       list(df.columns),
            }
        ))
        chunk_index += 1

    # --- Update metadata ---
    file_metadata["total_chunks"] = chunk_index
    file_metadata["total_rows"]   = len(df)
    file_metadata["total_cols"]   = len(df.columns)
    file_metadata["column_names"] = list(df.columns)
    file_metadata["has_tables"]   = True

    return chunks


# ============================================================
# EXCEL PARSER
# ============================================================
def _parse_excel(
    file_path: Path,
    file_metadata: dict
) -> list[dict]:
    """
    Reads all sheets from Excel file.
    Each sheet treated as separate table.
    """
    import pandas as pd

    try:
        excel_file = pd.ExcelFile(str(file_path))
        sheet_names = excel_file.sheet_names
        logger.info(f"Excel sheets found: {sheet_names}")
    except Exception as e:
        logger.error(f"Failed to open Excel file: {e}")
        return []

    chunks = []
    chunk_index = 0

    for sheet_name in sheet_names:
        try:
            df = pd.read_excel(
                str(file_path),
                sheet_name=sheet_name,
                engine="openpyxl"
            )

            if df.empty:
                logger.warning(f"Empty sheet: {sheet_name}")
                continue

            # Clean
            df = _clean_dataframe(df)
            logger.info(f"Sheet '{sheet_name}': {len(df)} rows x {len(df.columns)} cols")

            # --- Summary chunk per sheet ---
            summary = _build_summary(df, file_path.name, sheet_name=sheet_name)
            chunks.append(build_chunk(
                content       = summary,
                file_metadata = file_metadata,
                chunk_index   = chunk_index,
                chunk_type    = "text",
                section_h1    = sheet_name,
                extra         = {
                    "is_summary":   True,
                    "sheet_name":   sheet_name,
                    "total_rows":   len(df),
                    "total_cols":   len(df.columns),
                    "column_names": list(df.columns),
                }
            ))
            chunk_index += 1

            # --- Row batch chunks per sheet ---
            batch_size = 50
            for start in range(0, len(df), batch_size):
                end = min(start + batch_size, len(df))
                batch = df.iloc[start:end]

                markdown_table = batch.to_markdown(index=False)
                if not markdown_table:
                    continue

                chunks.append(build_chunk(
                    content       = markdown_table,
                    file_metadata = file_metadata,
                    chunk_index   = chunk_index,
                    chunk_type    = "table",
                    section_h1    = sheet_name,
                    extra         = {
                        "row_start":    start,
                        "row_end":      end,
                        "sheet_name":   sheet_name,
                        "total_rows":   len(df),
                        "total_cols":   len(df.columns),
                        "column_names": list(df.columns),
                    }
                ))
                chunk_index += 1

            # --- Column analysis per sheet ---
            col_analysis = _build_column_analysis(df, sheet_name=sheet_name)
            if col_analysis:
                chunks.append(build_chunk(
                    content       = col_analysis,
                    file_metadata = file_metadata,
                    chunk_index   = chunk_index,
                    chunk_type    = "text",
                    section_h1    = sheet_name,
                    extra         = {
                        "is_column_analysis": True,
                        "sheet_name":         sheet_name,
                    }
                ))
                chunk_index += 1

        except Exception as e:
            logger.error(f"Failed to parse sheet '{sheet_name}': {e}")
            continue

    file_metadata["total_chunks"] = chunk_index
    file_metadata["sheet_names"]  = sheet_names
    file_metadata["has_tables"]   = True

    return chunks


# ============================================================
# HELPERS
# ============================================================
def _read_csv_safe(file_path: Path):
    """
    Tries multiple encodings to read CSV.
    Many CSVs from Windows are not UTF-8.
    """
    import pandas as pd

    encodings = ["utf-8", "utf-8-sig", "latin-1", "cp1252"]

    for encoding in encodings:
        try:
            df = pd.read_csv(str(file_path), encoding=encoding)
            df = _clean_dataframe(df)
            return df
        except UnicodeDecodeError:
            continue
        except Exception as e:
            logger.error(f"CSV read failed with {encoding}: {e}")
            return None

    logger.error(f"Could not read CSV with any encoding: {file_path.name}")
    return None


def _clean_dataframe(df):
    """
    Cleans dataframe before chunking.
    Removes empty rows/cols, strips whitespace.
    """
    import pandas as pd

    # Drop fully empty rows and columns
    df = df.dropna(how="all")
    df = df.dropna(axis=1, how="all")

    # Strip whitespace from string columns
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].astype(str).str.strip()

    # Replace NaN with empty string for readability
    df = df.fillna("")

    return df


def _build_summary(
    df,
    file_name: str,
    sheet_name: str = None
) -> str:
    """
    Builds a natural language summary of the dataframe.
    This chunk helps LLM understand what the table contains
    before looking at raw rows.
    """
    location = f"sheet '{sheet_name}' in {file_name}" if sheet_name else file_name

    summary_lines = [
        f"This table is from {location}.",
        f"It contains {len(df)} rows and {len(df.columns)} columns.",
        f"Column names: {', '.join(str(c) for c in df.columns)}.",
    ]

    # Numeric column stats
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    if numeric_cols:
        summary_lines.append(f"Numeric columns: {', '.join(numeric_cols)}.")
        for col in numeric_cols[:3]:  # first 3 numeric cols only
            try:
                summary_lines.append(
                    f"  {col}: min={df[col].min()}, "
                    f"max={df[col].max()}, "
                    f"mean={round(df[col].mean(), 2)}"
                )
            except Exception:
                continue

    return "\n".join(summary_lines)


def _build_column_analysis(df, sheet_name: str = None) -> str:
    """
    Builds column level analysis chunk.
    Helps RAG answer questions about specific columns.
    """
    lines = []
    prefix = f"[Sheet: {sheet_name}] " if sheet_name else ""

    for col in df.columns:
        try:
            dtype = str(df[col].dtype)
            unique = df[col].nunique()
            sample = df[col].dropna().head(3).tolist()
            lines.append(
                f"{prefix}Column '{col}': type={dtype}, "
                f"unique values={unique}, "
                f"sample={sample}"
            )
        except Exception:
            continue

    return "\n".join(lines)