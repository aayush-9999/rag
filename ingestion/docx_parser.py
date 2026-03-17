import asyncio
from pathlib import Path
from utils.logger import get_logger
from ingestion.router import build_chunk

logger = get_logger(__name__)


async def parse_docx(file_path: Path, file_metadata: dict) -> list:
    return await asyncio.to_thread(_parse_docx_sync, file_path, file_metadata)


def _parse_docx_sync(file_path: Path, file_metadata: dict) -> list:
    logger.info(f"Parsing DOCX: {file_path.name}")
    try:
        from docling.document_converter import DocumentConverter
        converter = DocumentConverter()
        result = converter.convert(str(file_path))
        doc = result.document
        chunks = []
        chunk_index = 0
        current_h1 = current_h2 = current_h3 = None

        for item, level in doc.iterate_items():
            try:
                if isinstance(level, str):
                    level = int(level) if str(level).isdigit() else 1

                text = ""
                class_name = item.__class__.__name__

                if "Table" in class_name:
                    try:
                        text = item.export_to_markdown(doc)
                    except Exception:
                        try:
                            text = item.export_to_markdown()
                        except Exception:
                            text = str(item)
                elif hasattr(item, "text"):
                    raw = item.text
                    if isinstance(raw, str):
                        text = raw.strip()
                    elif hasattr(raw, "text"):
                        text = str(raw.text).strip()
                    else:
                        text = str(raw).strip()

                if not text or len(text) < 3:
                    continue

                if "SectionHeader" in class_name or "Heading" in class_name:
                    if level == 1: current_h1 = text
                    elif level == 2: current_h2 = text
                    else: current_h3 = text
                    chunks.append(build_chunk(
                        content=text,
                        file_metadata=file_metadata,
                        chunk_index=chunk_index,
                        chunk_type="heading",
                        section_h1=current_h1,
                        section_h2=current_h2,
                        section_h3=current_h3
                    ))
                    chunk_index += 1

                elif "Table" in class_name:
                    chunks.append(build_chunk(
                        content=text,
                        file_metadata=file_metadata,
                        chunk_index=chunk_index,
                        chunk_type="table",
                        section_h1=current_h1,
                        table_id=f"table_{chunk_index}"
                    ))
                    chunk_index += 1
                    file_metadata["has_tables"] = True

                elif len(text) > 10:
                    chunks.append(build_chunk(
                        content=text,
                        file_metadata=file_metadata,
                        chunk_index=chunk_index,
                        chunk_type="text",
                        section_h1=current_h1,
                        section_h2=current_h2,
                        section_h3=current_h3
                    ))
                    chunk_index += 1

            except Exception as e:
                logger.warning(f"Skipping item: {e}")
                continue

        if chunks:
            logger.info(f"Docling parsed DOCX: {file_path.name} → {len(chunks)} chunks")
            return chunks

        logger.warning(f"Docling returned 0 chunks — trying fallback")
        return _parse_docx_fallback(file_path, file_metadata)

    except Exception as e:
        logger.warning(f"Docling failed for {file_path.name}: {e} — trying fallback")
        return _parse_docx_fallback(file_path, file_metadata)


def _parse_docx_fallback(file_path: Path, file_metadata: dict) -> list:
    try:
        from docx import Document
        import re

        doc = Document(str(file_path))
        chunks = []
        chunk_index = 0
        current_h1 = current_h2 = current_h3 = None
        buffer = []

        def flush_buffer():
            nonlocal chunk_index
            if buffer:
                combined = " ".join(buffer).strip()
                if len(combined) > 5:
                    chunks.append(build_chunk(
                        content=combined,
                        file_metadata=file_metadata,
                        chunk_index=chunk_index,
                        chunk_type="text",
                        section_h1=current_h1,
                        section_h2=current_h2,
                        section_h3=current_h3
                    ))
                    chunk_index += 1
                buffer.clear()

        for para in doc.paragraphs:
            text = para.text.strip()
            if not text:
                flush_buffer()
                continue
            style = para.style.name.lower() if para.style else ""

            if "heading 1" in style:
                flush_buffer()
                current_h1 = text
                current_h2 = current_h3 = None
                chunks.append(build_chunk(
                    content=text,
                    file_metadata=file_metadata,
                    chunk_index=chunk_index,
                    chunk_type="heading",
                    section_h1=current_h1
                ))
                chunk_index += 1

            elif "heading 2" in style:
                flush_buffer()
                current_h2 = text
                chunks.append(build_chunk(
                    content=text,
                    file_metadata=file_metadata,
                    chunk_index=chunk_index,
                    chunk_type="heading",
                    section_h1=current_h1,
                    section_h2=current_h2
                ))
                chunk_index += 1

            elif "heading 3" in style:
                flush_buffer()
                current_h3 = text
                chunks.append(build_chunk(
                    content=text,
                    file_metadata=file_metadata,
                    chunk_index=chunk_index,
                    chunk_type="heading",
                    section_h1=current_h1,
                    section_h2=current_h2,
                    section_h3=current_h3
                ))
                chunk_index += 1

            else:
                buffer.append(text)

        flush_buffer()

        # Tables
        for table in doc.tables:
            rows = []
            for row in table.rows:
                cells = [c.text.strip() for c in row.cells if c.text.strip()]
                if cells:
                    rows.append(" | ".join(cells))
            if rows:
                table_text = "\n".join(rows)
                chunks.append(build_chunk(
                    content=table_text,
                    file_metadata=file_metadata,
                    chunk_index=chunk_index,
                    chunk_type="table",
                    table_id=f"table_{chunk_index}"
                ))
                chunk_index += 1
                file_metadata["has_tables"] = True

        # XML fallback for text boxes
        if not chunks:
            full_xml = doc.element.xml
            texts = re.findall(r'<w:t[^>]*>([^<]+)</w:t>', full_xml)
            all_text = " ".join(t.strip() for t in texts if t.strip())
            if all_text:
                chunks.append(build_chunk(
                    content=all_text,
                    file_metadata=file_metadata,
                    chunk_index=0
                ))

        logger.info(
            f"python-docx fallback parsed {len(chunks)} chunks from {file_path.name}"
        )
        return chunks

    except Exception as e:
        logger.error(f"python-docx fallback failed: {e}")
        return []