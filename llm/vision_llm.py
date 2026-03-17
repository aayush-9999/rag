import asyncio
from pathlib import Path
from utils.logger import get_logger
from config.settings import get_settings

logger = get_logger(__name__)
settings = get_settings()


# ============================================================
# VISION LLM
# Primary   — Moondream2 via Ollama (local, 1.8B, fits 4GB VRAM)
# Fallback  — Gemini API (when local fails or quality needed)
# Handles   — images, charts, diagrams, tables as images
# ============================================================


# ============================================================
# MAIN — describe or query an image
# ============================================================
async def process_image(
    image_path: str | Path,
    query: str,
    use_api: bool = False
) -> str:
    """
    Main entry point for image understanding.
    Sends image + query to vision LLM.
    Returns text description or answer.

    use_api=True  → forces Gemini API (better quality)
    use_api=False → tries Moondream2 first, falls back to API
    """
    path = Path(image_path)

    if not path.exists():
        logger.error(f"Image not found: {image_path}")
        return "[Image not found]"

    logger.info(
        f"Processing image: {path.name} — "
        f"mode: {'api' if use_api else 'local'}"
    )

    if use_api:
        return await _process_with_gemini(path, query)

    # Try local first
    try:
        result = await _process_with_moondream(path, query)
        if result and len(result.strip()) > 10:
            return result
        logger.warning("Moondream returned empty — trying API fallback")
    except Exception as e:
        logger.warning(f"Moondream failed: {e} — trying API fallback")

    # API fallback
    return await _process_with_gemini(path, query)


# ============================================================
# MOONDREAM2 — local vision LLM
# ============================================================
async def _process_with_moondream(
    image_path: Path,
    query: str
) -> str:
    """
    Uses Moondream2 via Ollama for local image understanding.
    1.8B model — fits comfortably in 4GB VRAM.
    Good for: document images, charts, simple diagrams.
    """
    return await asyncio.to_thread(
        _moondream_sync,
        image_path,
        query
    )


def _moondream_sync(
    image_path: Path,
    query: str
) -> str:
    """
    Synchronous Moondream call via Ollama.
    Ollama handles Moondream's multimodal input natively.
    """
    try:
        import ollama
        import base64

        # Read and encode image to base64
        with open(image_path, "rb") as f:
            image_data = base64.b64encode(f.read()).decode("utf-8")

        logger.info(f"Sending image to Moondream: {image_path.name}")

        response = ollama.generate(
            model=settings.llm_vision_local_model,   # moondream
            prompt=_build_vision_prompt(query),
            images=[image_data],
            options={
                "temperature":  0.3,    # lower temp for factual image description
                "num_predict":  512,    # enough for detailed description
                "num_ctx":      4096,
                "num_gpu":      99,
            }
        )

        result = response.get("response", "").strip()
        logger.info(f"Moondream response length: {len(result)} chars")
        return result

    except Exception as e:
        logger.error(f"Moondream sync call failed: {e}")
        raise


# ============================================================
# GEMINI API — fallback vision LLM
# ============================================================
async def _process_with_gemini(
    image_path: Path,
    query: str
) -> str:
    """
    Uses Gemini API for image understanding.
    Better quality than Moondream for complex images.
    Used as fallback or when use_api=True.
    """
    return await asyncio.to_thread(
        _gemini_vision_sync,
        image_path,
        query
    )


def _gemini_vision_sync(
    image_path: Path,
    query: str
) -> str:
    """
    Synchronous Gemini API vision call.
    Sends image as base64 with query.
    """
    try:
        from google import genai
        from google.genai import types
        import base64

        client = genai.Client(api_key=settings.gemini_api_key)

        # Read image
        with open(image_path, "rb") as f:
            image_bytes = f.read()

        # Detect mime type
        mime_type = _get_mime_type(image_path)

        logger.info(f"Sending image to Gemini: {image_path.name}")

        response = client.models.generate_content(
            model=settings.llm_vision_api_model,
            contents=[
                types.Content(
                    parts=[
                        types.Part(
                            inline_data=types.Blob(
                                mime_type=mime_type,
                                data=base64.b64encode(image_bytes).decode()
                            )
                        ),
                        types.Part(
                            text=_build_vision_prompt(query)
                        )
                    ]
                )
            ]
        )

        result = response.text.strip()
        logger.info(f"Gemini vision response length: {len(result)} chars")
        return result

    except Exception as e:
        logger.error(f"Gemini vision call failed: {e}")
        return f"[Could not process image: {str(e)}]"


# ============================================================
# BATCH PROCESS — multiple images in results
# ============================================================
async def process_image_chunks(
    image_chunks: list[dict],
    query: str,
    use_api: bool = False
) -> list[dict]:
    """
    Processes multiple image chunks found in retrieval results.
    Adds vision_description to each image chunk.
    Called by RAG pipeline when image chunks are retrieved.
    """
    if not image_chunks:
        return []

    logger.info(f"Processing {len(image_chunks)} image chunks")

    # Process images concurrently — up to 3 at once
    semaphore = asyncio.Semaphore(3)

    async def process_one(chunk: dict) -> dict:
        async with semaphore:
            image_path = (
                chunk.get("image_path") or
                chunk.get("payload", {}).get("image_path")
            )

            if not image_path:
                chunk["vision_description"] = chunk.get("ocr_text", "[No image path]")
                return chunk

            description = await process_image(
                image_path=image_path,
                query=query,
                use_api=use_api
            )

            chunk["vision_description"] = description

            # Update content with vision description
            if description and len(description) > 10:
                chunk["content"] = (
                    f"[IMAGE DESCRIPTION]\n{description}\n\n"
                    f"[OCR TEXT]\n{chunk.get('ocr_text', '')}"
                ).strip()

            return chunk

    tasks = [process_one(chunk) for chunk in image_chunks]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    # Handle exceptions
    processed = []
    for i, result in enumerate(results):
        if isinstance(result, Exception):
            logger.error(f"Image chunk processing failed: {result}")
            image_chunks[i]["vision_description"] = "[Processing failed]"
            processed.append(image_chunks[i])
        else:
            processed.append(result)

    logger.info(f"Image processing complete — {len(processed)} chunks")
    return processed


# ============================================================
# DESCRIBE IMAGE — standalone utility
# ============================================================
async def describe_image(
    image_path: str | Path,
    detail_level: str = "medium"
) -> str:
    """
    Generates general description of an image.
    Used at ingestion time to enrich image chunks.
    detail_level: "brief" / "medium" / "detailed"
    """
    prompts = {
        "brief":    "Describe this image in one sentence.",
        "medium":   "Describe this image including any text, charts, tables, or diagrams visible.",
        "detailed": (
            "Provide a detailed description of this image. "
            "Include: all visible text, numbers, chart titles, "
            "axis labels, table headers, key data points, "
            "and overall purpose of the visual."
        )
    }

    query = prompts.get(detail_level, prompts["medium"])
    return await process_image(image_path, query)


# ============================================================
# HELPERS
# ============================================================
def _build_vision_prompt(query: str) -> str:
    """
    Builds vision prompt combining query with instructions.
    """
    return (
        f"You are analyzing an image from a document. "
        f"Answer the following question based on what you see:\n\n"
        f"{query}\n\n"
        f"If the image contains text, tables, or charts, "
        f"include the relevant information in your answer. "
        f"Be specific and factual."
    )


def _get_mime_type(image_path: Path) -> str:
    """
    Returns MIME type based on file extension.
    Required by Gemini API.
    """
    mime_map = {
        ".jpg":  "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png":  "image/png",
        ".webp": "image/webp",
        ".gif":  "image/gif",
        ".bmp":  "image/bmp",
        ".tiff": "image/tiff",
    }
    ext = image_path.suffix.lower()
    return mime_map.get(ext, "image/jpeg")


# ============================================================
# HEALTH CHECK
# ============================================================
async def check_vision_health() -> dict:
    """
    Checks if vision LLM is available.
    Tests both local and API.
    """
    health = {
        "moondream_available": False,
        "gemini_available":    False,
    }

    # Check Moondream via Ollama
    try:
        import ollama
        models = await asyncio.to_thread(ollama.list)
        model_names = [m["name"] for m in models.get("models", [])]
        health["moondream_available"] = any(
            "moondream" in name.lower()
            for name in model_names
        )
    except Exception as e:
        logger.warning(f"Moondream health check failed: {e}")

    # Check Gemini API
    try:
        if settings.gemini_api_key:
            health["gemini_available"] = True
    except Exception:
        pass

    return health
# ```

# ---

# ## Key Things to Understand
# ```
# Semaphore(3)            →  max 3 images processed concurrently
#                             prevents overwhelming VRAM
#                             too many parallel = OOM crash

# base64 encoding         →  both Ollama and Gemini take base64
#                             not file path — actual image bytes
#                             encoded as string

# temperature = 0.3       →  lower than text generation
#                             image description should be factual
#                             not creative

# vision_description      →  added to chunk after processing
#                             content field updated with description
#                             LLM gets both OCR text + visual description

# describe_image()        →  called at ingestion time
#                             enriches image chunks with description
#                             stored in payload for retrieval

# _build_vision_prompt()  →  consistent prompt structure
#                             tells LLM to focus on text/charts/tables
#                             document images often have structured data

# process_image_chunks()  →  batch processor for retrieval results
#                             only called when image chunks retrieved
#                             not at ingestion — at query time
# ```

# ---

## VRAM Flow With Vision
# ```
# Query has images in results
#         ↓
# unload reranker         →  free VRAM
#         ↓
# load Moondream          →  1.8GB VRAM
#         ↓
# process each image      →  description generated
#         ↓
# unload Moondream        →  free VRAM
#         ↓
# load Phi-3.5            →  2.5GB VRAM
#         ↓
# generate final answer   →  with image descriptions in context