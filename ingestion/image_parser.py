import asyncio
from pathlib import Path
from utils.logger import get_logger
from ingestion.router import build_chunk

logger = get_logger(__name__)


# ============================================================
# MAIN IMAGE PARSER
# ============================================================
async def parse_image(
    file_path: Path,
    file_metadata: dict
) -> list[dict]:
    """
    Primary   — Docling OCR (best for document style images)
    Fallback1 — EasyOCR (noisy/handwritten images)
    Fallback2 — Pytesseract (fast, clean printed text)
    Always stores raw image path for ColPali embedding later.
    """
    logger.info(f"Parsing image: {file_path.name}")

    # Always build image chunk first — ColPali needs raw image path
    # regardless of whether OCR succeeds or fails
    image_chunk = _build_image_chunk(file_path, file_metadata, ocr_text="")

    # Try OCR to extract text
    ocr_text = ""

    try:
        ocr_text = await asyncio.to_thread(_ocr_with_docling, file_path)
        logger.info(f"Docling OCR succeeded for {file_path.name}")
    except Exception as e:
        logger.warning(f"Docling OCR failed: {e} — trying EasyOCR")

        try:
            ocr_text = await asyncio.to_thread(_ocr_with_easyocr, file_path)
            logger.info(f"EasyOCR succeeded for {file_path.name}")
        except Exception as e2:
            logger.warning(f"EasyOCR failed: {e2} — trying pytesseract")

            try:
                ocr_text = await asyncio.to_thread(_ocr_with_tesseract, file_path)
                logger.info(f"Pytesseract succeeded for {file_path.name}")
            except Exception as e3:
                logger.error(f"All OCR methods failed for {file_path.name}: {e3}")

    # Update image chunk with OCR text if extracted
    image_chunk["content"] = ocr_text.strip() if ocr_text.strip() else "[IMAGE — no text extracted]"
    image_chunk["ocr_text"] = ocr_text.strip()
    image_chunk["has_ocr_text"] = bool(ocr_text.strip())

    # Update metadata
    file_metadata["total_chunks"] = 1
    file_metadata["has_images"] = True
    file_metadata["has_ocr_text"] = bool(ocr_text.strip())

    return [image_chunk]


# ============================================================
# BUILD IMAGE CHUNK
# ============================================================
def _build_image_chunk(
    file_path: Path,
    file_metadata: dict,
    ocr_text: str
) -> dict:
    """
    Builds chunk for image file.
    Stores image path for ColPali to embed later.
    """
    image_id = f"image_{file_metadata['file_hash'][:8]}_0"

    chunk = build_chunk(
        content       = ocr_text if ocr_text else "[IMAGE]",
        file_metadata = file_metadata,
        chunk_index   = 0,
        chunk_type    = "image",
        image_id      = image_id,
        extra         = {
            # ColPali needs this path to embed the image visually
            "image_path":      str(file_path.resolve()),
            "image_file_name": file_path.name,
            "image_format":    file_path.suffix.lower().strip("."),
            "needs_colpali":   True,    # flag for embedding pipeline
        }
    )
    return chunk


# ============================================================
# OCR — DOCLING (primary)
# ============================================================
def _ocr_with_docling(file_path: Path) -> str:
    """
    Uses Docling OCR pipeline for document style images.
    Best for: scanned documents, PDFs as images, structured layouts.
    """
    from docling.document_converter import DocumentConverter
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions

    pipeline_options = PdfPipelineOptions()
    pipeline_options.do_ocr = True
    pipeline_options.do_table_structure = False  # images don't need table extraction

    converter = DocumentConverter()
    result = converter.convert(str(file_path))
    doc = result.document

    texts = []
    for element, _ in doc.iterate_items():
        element_type = type(element).__name__
        if element_type == "TextItem":
            text = element.text.strip()
            if text:
                texts.append(text)

    return "\n".join(texts)


# ============================================================
# OCR — EASYOCR (fallback 1)
# ============================================================
def _ocr_with_easyocr(file_path: Path) -> str:
    """
    Uses EasyOCR for noisy or handwritten images.
    Best for: photos of documents, handwriting, low quality scans.
    Slower than tesseract but more accurate on messy images.
    """
    import easyocr

    # Initialize reader — English only, no GPU on 4GB VRAM to save memory
    reader = easyocr.Reader(["en"], gpu=False)
    results = reader.readtext(str(file_path))

    # results = [(bbox, text, confidence), ...]
    # Filter low confidence results
    texts = [
        text for (_, text, confidence) in results
        if confidence > 0.5 and text.strip()
    ]

    return " ".join(texts)


# ============================================================
# OCR — PYTESSERACT (fallback 2)
# ============================================================
def _ocr_with_tesseract(file_path: Path) -> str:
    """
    Uses Pytesseract for clean printed text images.
    Best for: clean scans, typed documents, clear fonts.
    Fastest OCR option.
    """
    import pytesseract
    from PIL import Image

    img = Image.open(str(file_path))

    # Preprocess — convert to RGB if needed
    if img.mode not in ("RGB", "L"):
        img = img.convert("RGB")

    # PSM 3 — fully automatic page segmentation (best for documents)
    config = "--psm 3 --oem 3"
    text = pytesseract.image_to_string(img, config=config)

    return text.strip()



# ```

# ---

# ## Key Things to Understand
# ```
# three OCR layers        →  Docling → EasyOCR → Tesseract
#                            each fallback only triggers if previous fails
#                            never crashes — always returns something

# needs_colpali: True     →  CRITICAL flag
#                            embedding pipeline checks this
#                            if True → ColPali embeds the raw image visually
#                            if False → only text gets embedded

# image_path stored       →  ColPali needs the actual file path
#                            not the text — the raw pixels
#                            this is how visual embedding works

# gpu=False in EasyOCR    →  your 4GB VRAM is reserved for LLM
#                            OCR runs on CPU — slower but stable
#                            don't change this on your hardware

# confidence > 0.5        →  filters out garbage OCR results
#                            EasyOCR returns confidence per word
#                            low confidence = likely wrong
# ```

# ---

# ## What Happens After This
# ```
# image_parser returns chunk with:
# ├── content      = OCR extracted text (for text embedding → bge-m3)
# ├── image_path   = raw file path     (for visual embedding → ColPali)
# └── needs_colpali = True

# embedding pipeline sees needs_colpali = True
# ├── bge-m3   embeds the OCR text
# └── ColPali  embeds the raw image pixels

# Both vectors stored in Qdrant on same chunk
# Query hits either text vector OR image vector