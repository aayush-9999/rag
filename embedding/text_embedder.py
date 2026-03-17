import asyncio
import httpx
from utils.logger import get_logger
from config.settings import get_settings

logger   = get_logger(__name__)
settings = get_settings()

# ============================================================
# TEXT EMBEDDER — nomic-embed-text via Ollama
# Already installed, no download needed
# 768 dim vectors, fast, runs locally
# ============================================================

EMBEDDING_MODEL = "nomic-embed-text"
EMBEDDING_DIM   = 768
OLLAMA_URL      = "http://localhost:11434/api/embeddings"

_model_verified = False


# ============================================================
# SINGLE EMBED
# ============================================================
async def embed_text(text: str) -> list[float]:
    """
    Embeds a single text string.
    Returns 768-dim vector.
    """
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(
                OLLAMA_URL,
                json={
                    "model":  EMBEDDING_MODEL,
                    "prompt": text
                }
            )
            data = response.json()
            return data.get("embedding", [])

    except Exception as e:
        logger.error(f"Text embedding failed: {e}")
        return [0.0] * EMBEDDING_DIM


# ============================================================
# BATCH EMBED
# ============================================================
async def embed_texts_batch(
    texts: list[str],
    batch_size: int = 32
) -> list[list[float]]:
    """
    Embeds multiple texts in batches.
    Returns list of 768-dim vectors.
    """
    all_vectors = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]

        # Embed batch concurrently
        tasks   = [embed_text(t) for t in batch]
        vectors = await asyncio.gather(*tasks)
        all_vectors.extend(vectors)

        logger.debug(
            f"Embedded batch {i//batch_size + 1} — "
            f"{len(all_vectors)}/{len(texts)}"
        )

    return all_vectors


# ============================================================
# EMBED CHUNKS
# ============================================================
async def embed_chunks(chunks: list[dict]) -> list[dict]:
    """
    Adds dense_vector to each chunk.
    Skips pure image chunks.
    Returns chunks with dense_vector added.
    """
    # Separate text vs image chunks
    text_chunks  = []
    image_chunks = []

    for chunk in chunks:
        if chunk.get("chunk_type") == "image" and not chunk.get("content"):
            image_chunks.append(chunk)
        else:
            text_chunks.append(chunk)

    if not text_chunks:
        return chunks

    logger.info(
        f"Embedding {len(text_chunks)} text chunks "
        f"with {EMBEDDING_MODEL}"
    )

    # Get all texts
    texts = [
        chunk.get("content", "") or chunk.get("caption", "")
        for chunk in text_chunks
    ]

    # Embed all
    vectors = await embed_texts_batch(texts)

    # Add vectors to chunks
    for chunk, vector in zip(text_chunks, vectors):
        chunk["dense_vector"] = vector

    # Image chunks — mark as needing colpali
    for chunk in image_chunks:
        chunk["needs_colpali"] = True

    logger.info(f"Text embedding complete — {len(text_chunks)} vectors")
    return text_chunks + image_chunks


# ============================================================
# EMBED QUERY
# ============================================================
async def embed_query(query: str) -> list[float]:
    """
    Embeds a search query.
    Same model as documents — required for cosine similarity.
    """
    return await embed_text(query)


# ============================================================
# HEALTH CHECK
# ============================================================
async def check_embedder_health() -> dict:
    """
    Verifies nomic-embed-text is available in Ollama.
    """
    try:
        vector = await embed_text("test")
        if len(vector) == EMBEDDING_DIM:
            return {
                "available": True,
                "model":     EMBEDDING_MODEL,
                "dim":       EMBEDDING_DIM
            }
        else:
            return {
                "available": False,
                "error":     f"Wrong dim: {len(vector)}"
            }
    except Exception as e:
        return {
            "available": False,
            "error":     str(e)
        }