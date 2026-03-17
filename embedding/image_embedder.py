import asyncio
from pathlib import Path
from utils.logger import get_logger
from config.settings import get_settings

logger = get_logger(__name__)
settings = get_settings()


# ============================================================
# IMAGE EMBEDDER — ColPali
# Generates multi-vector visual embeddings
# For images, PDF pages, charts, diagrams, tables as images
# ============================================================

# Module level model cache
_model = None
_processor = None


def get_colpali_model():
    """
    Returns cached ColPali model + processor.
    Loads on first call, reuses after.
    """
    global _model, _processor

    if _model is not None and _processor is not None:
        return _model, _processor

    try:
        import torch
        from colpali_engine.models import ColPali, ColPaliProcessor

        logger.info(f"Loading ColPali model: {settings.colpali_model}")

        # Load on CPU first if VRAM tight — ColPali is heavy
        device = _get_device()

        _model = ColPali.from_pretrained(
            settings.colpali_model,
            torch_dtype=torch.float16,    # fp16 — saves VRAM
            device_map=device
        )
        _model.eval()

        _processor = ColPaliProcessor.from_pretrained(
            settings.colpali_model
        )

        logger.info(f"ColPali loaded on {device}")
        return _model, _processor

    except Exception as e:
        logger.error(f"Failed to load ColPali: {e}")
        raise


def _get_device() -> str:
    """
    Determines best device for ColPali.
    On 4GB VRAM — careful about what else is loaded.
    """
    try:
        import torch
        if torch.cuda.is_available():
            # Check available VRAM
            free_vram = torch.cuda.mem_get_info()[0] / (1024 ** 3)
            logger.info(f"Free VRAM: {free_vram:.2f} GB")

            if free_vram >= 2.0:
                return "cuda"
            else:
                logger.warning(
                    "Low VRAM — loading ColPali on CPU. "
                    "Will be slower."
                )
                return "cpu"
    except Exception:
        pass
    return "cpu"


# ============================================================
# EMBED SINGLE IMAGE
# ============================================================
def embed_image(image_path: str | Path) -> list[list[float]]:
    """
    Embeds a single image using ColPali.
    Returns multi-vector — list of patch vectors.
    ColPali doesn't return single vector like bge-m3.
    It returns one vector per image patch (late interaction).
    """
    path = Path(image_path)

    if not path.exists():
        logger.error(f"Image not found: {image_path}")
        return []

    try:
        import torch
        from PIL import Image

        model, processor = get_colpali_model()

        # Load image
        image = Image.open(path)

        # Convert to RGB if needed
        if image.mode not in ("RGB", "L"):
            image = image.convert("RGB")

        # Process image
        with torch.no_grad():
            inputs = processor(
                images=[image],
                return_tensors="pt"
            ).to(model.device)

            # ColPali returns patch embeddings
            embeddings = model(**inputs)

        # Convert to list of vectors
        # Shape: (1, num_patches, embedding_dim)
        patch_vectors = embeddings[0].cpu().float().tolist()

        logger.debug(
            f"ColPali embedded image: {path.name} — "
            f"{len(patch_vectors)} patches"
        )
        return patch_vectors

    except Exception as e:
        logger.error(f"Image embedding failed for {image_path}: {e}")
        return []


# ============================================================
# EMBED QUERY FOR IMAGE SEARCH
# ============================================================
def embed_query_for_image(query: str) -> list[list[float]]:
    """
    Embeds text query for image retrieval.
    ColPali embeds queries differently from images.
    Both query and image must use ColPali for comparison.
    """
    if not query or not query.strip():
        logger.warning("Empty query for image embedding")
        return []

    try:
        import torch

        model, processor = get_colpali_model()

        with torch.no_grad():
            inputs = processor(
                text=[query],
                return_tensors="pt",
                padding=True
            ).to(model.device)

            query_embeddings = model(**inputs)

        query_vectors = query_embeddings[0].cpu().float().tolist()
        logger.debug(f"ColPali query embedded — {len(query_vectors)} vectors")
        return query_vectors

    except Exception as e:
        logger.error(f"Query embedding failed: {e}")
        return []


# ============================================================
# MAXSIM SCORING — ColPali retrieval scoring
# ============================================================
def maxsim_score(
    query_vectors: list[list[float]],
    doc_vectors: list[list[float]]
) -> float:
    """
    MaxSim scoring for ColPali late interaction.
    Each query patch finds its best matching doc patch.
    Final score = sum of max similarities.
    This is how ColPali retrieval works — not cosine on single vector.
    """
    if not query_vectors or not doc_vectors:
        return 0.0

    try:
        import numpy as np

        q = np.array(query_vectors)   # (num_query_patches, dim)
        d = np.array(doc_vectors)     # (num_doc_patches, dim)

        # Normalize
        q = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-8)
        d = d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-8)

        # Similarity matrix (num_query_patches, num_doc_patches)
        sim_matrix = np.dot(q, d.T)

        # Max similarity per query patch
        max_sims = sim_matrix.max(axis=1)

        # Sum of max similarities = MaxSim score
        score = float(max_sims.sum())
        return score

    except Exception as e:
        logger.error(f"MaxSim scoring failed: {e}")
        return 0.0


# ============================================================
# EMBED IMAGE CHUNKS — ingestion pipeline
# ============================================================
async def embed_image_chunks(chunks: list[dict]) -> list[dict]:
    """
    Embeds all image chunks using ColPali.
    Only processes chunks with needs_colpali = True.
    Adds 'image_vectors' key to each image chunk.
    """
    if not chunks:
        return []

    image_chunks = [
        (i, chunk) for i, chunk in enumerate(chunks)
        if chunk.get("needs_colpali") or chunk.get("chunk_type") == "image"
    ]

    if not image_chunks:
        logger.info("No image chunks to embed")
        return chunks

    logger.info(f"Embedding {len(image_chunks)} image chunks with ColPali")

    for i, chunk in image_chunks:
        image_path = chunk.get("extra", {}).get("image_path") or \
                     chunk.get("image_path")

        if not image_path:
            logger.warning(f"No image path found for chunk {chunk.get('chunk_id')}")
            chunks[i]["image_vectors"] = None
            continue

        try:
            # Run in thread — ColPali inference is heavy
            patch_vectors = await asyncio.to_thread(
                embed_image, image_path
            )

            chunks[i]["image_vectors"] = patch_vectors
            chunks[i]["colpali_patch_count"] = len(patch_vectors)
            chunks[i]["vector_model_image"] = "colpali"

            logger.debug(
                f"ColPali embedded chunk {chunk.get('chunk_id')} — "
                f"{len(patch_vectors)} patches"
            )

        except Exception as e:
            logger.error(
                f"ColPali embedding failed for chunk "
                f"{chunk.get('chunk_id')}: {e}"
            )
            chunks[i]["image_vectors"] = None

    logger.info("Image embedding complete")
    return chunks


# ============================================================
# ASYNC WRAPPERS
# ============================================================
async def embed_image_async(image_path: str | Path) -> list[list[float]]:
    """Async wrapper for embed_image."""
    return await asyncio.to_thread(embed_image, image_path)


async def embed_query_for_image_async(query: str) -> list[list[float]]:
    """Async wrapper for embed_query_for_image."""
    return await asyncio.to_thread(embed_query_for_image, query)


# ============================================================
# MEMORY MANAGEMENT
# ============================================================
def unload_colpali():
    """
    Unloads ColPali from VRAM.
    Call this after bulk ingestion is complete
    to free VRAM for LLM inference.
    On 4GB VRAM — cannot have both loaded simultaneously.
    """
    global _model, _processor

    try:
        import torch
        import gc

        if _model is not None:
            _model.cpu()
            del _model
            _model = None

        if _processor is not None:
            del _processor
            _processor = None

        gc.collect()
        torch.cuda.empty_cache()

        logger.info("ColPali unloaded from VRAM")

    except Exception as e:
        logger.error(f"Failed to unload ColPali: {e}")