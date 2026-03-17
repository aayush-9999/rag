import asyncio
from pathlib import Path
from utils.logger import get_logger
from ingestion.router import build_chunk

logger = get_logger(__name__)


async def parse_pdf(file_path: Path, file_metadata: dict) -> list:
    logger.info(f"Parsing PDF: {file_path.name}")
    try:
        chunks = await asyncio.to_thread(_parse_with_docling, file_path, file_metadata)
        if chunks:
            logger.info(f"Docling parsed {len(chunks)} chunks from {file_path.name}")
            return chunks
    except Exception as e:
        logger.warning(f"Docling failed for {file_path.name}: {e} — trying fallback")

    try:
        chunks = await asyncio.to_thread(_parse_pdf_pymupdf, file_path, file_metadata)
        logger.info(f"PyMuPDF fallback parsed {len(chunks)} chunks from {file_path.name}")
        return chunks
    except Exception as e:
        logger.error(f"Both parsers failed: {e}")
        return []


def _parse_with_docling(file_path: Path, file_metadata: dict) -> list:
    from docling.document_converter import DocumentConverter
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import PdfFormatOption

    pipeline_options = PdfPipelineOptions()
    pipeline_options.do_ocr = True
    pipeline_options.do_table_structure = True

    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
        }
    )

    result = converter.convert(str(file_path))
    doc = result.document
    chunks = []
    chunk_index = 0
    current_h1 = current_h2 = current_h3 = None

    for element, level in doc.iterate_items():
        element_type = type(element).__name__

        if element_type == "SectionHeaderItem":
            text = element.text.strip()
            if not text:
                continue
            heading_level = getattr(element, "level", 1)
            if heading_level == 1:
                current_h1 = text
                current_h2 = current_h3 = None
            elif heading_level == 2:
                current_h2 = text
                current_h3 = None
            elif heading_level == 3:
                current_h3 = text
            chunks.append(build_chunk(
                content=text, file_metadata=file_metadata,
                chunk_index=chunk_index, chunk_type="heading",
                page_number=_get_page(element),
                section_h1=current_h1, section_h2=current_h2, section_h3=current_h3
            ))
            chunk_index += 1

        elif element_type == "TextItem":
            text = element.text.strip()
            if not text or len(text) < 3:  # ← changed from 20 to 3
                continue
            chunks.append(build_chunk(
                content=text, file_metadata=file_metadata,
                chunk_index=chunk_index, chunk_type="text",
                page_number=_get_page(element),
                section_h1=current_h1, section_h2=current_h2, section_h3=current_h3
            ))
            chunk_index += 1

        elif element_type == "TableItem":
            try:
                table_md = element.export_to_markdown()
                if not table_md.strip():
                    continue
                chunks.append(build_chunk(
                    content=table_md, file_metadata=file_metadata,
                    chunk_index=chunk_index, chunk_type="table",
                    page_number=_get_page(element),
                    section_h1=current_h1,
                    table_id=f"table_{file_metadata['file_hash'][:8]}_{chunk_index}"
                ))
                chunk_index += 1
            except Exception as e:
                logger.warning(f"Table extraction failed: {e}")

        elif element_type == "PictureItem":
            image_id = f"image_{file_metadata['file_hash'][:8]}_{chunk_index}"
            caption = getattr(element, "caption", "") or ""
            chunks.append(build_chunk(
                content=caption if caption else "[IMAGE]",
                file_metadata=file_metadata,
                chunk_index=chunk_index, chunk_type="image",
                page_number=_get_page(element),
                section_h1=current_h1,
                image_id=image_id
            ))
            chunk_index += 1

    # Safety scan — add page 1 raw text if email/phone missing
    import re
    has_email = any('@' in c.get('content', '') for c in chunks)
    has_phone = any(re.search(r'\d{7,}', c.get('content', '')) for c in chunks)

    if not has_email or not has_phone:
        try:
            import fitz
            doc_fitz = fitz.open(str(file_path))
            page1_text = doc_fitz[0].get_text().strip()
            doc_fitz.close()
            if page1_text:
                chunks.insert(0, build_chunk(
                    content=page1_text[:2000],
                    file_metadata=file_metadata,
                    chunk_index=0,
                    chunk_type="text",
                    page_number=1
                ))
                logger.info("Added page 1 safety chunk — contact info preserved")
        except Exception as e:
            logger.warning(f"Safety scan failed: {e}")

    file_metadata["total_pages"] = _get_total_pages(doc)
    file_metadata["has_tables"] = any(c["chunk_type"] == "table" for c in chunks)
    file_metadata["has_images"] = any(c["chunk_type"] == "image" for c in chunks)
    return chunks


def _parse_pdf_pymupdf(file_path: Path, file_metadata: dict) -> list:
    import fitz
    chunks = []
    doc = fitz.open(str(file_path))
    file_metadata["total_pages"] = len(doc)

    for page_num, page in enumerate(doc, 1):
        text = page.get_text().strip()
        if not text:
            continue
        paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
        if not paragraphs:
            chunks.append(build_chunk(
                content=text, file_metadata=file_metadata,
                chunk_index=len(chunks), page_number=page_num
            ))
        else:
            for para in paragraphs:
                if len(para) > 5:
                    chunks.append(build_chunk(
                        content=para, file_metadata=file_metadata,
                        chunk_index=len(chunks), page_number=page_num
                    ))

    doc.close()
    logger.info(f"PyMuPDF parsed: {file_path.name} → {len(chunks)} chunks")
    return chunks


def _get_page(element) -> int | None:
    try:
        prov = element.prov
        if prov and len(prov) > 0:
            return prov[0].page_no
    except Exception:
        pass
    return None


def _get_total_pages(doc) -> int:
    try:
        pages = set()
        for element, _ in doc.iterate_items():
            page = _get_page(element)
            if page:
                pages.add(page)
        return max(pages) if pages else 0
    except Exception:
        return 0