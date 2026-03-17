from utils.logger import get_logger
from config.settings import get_settings
import os
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
logger = get_logger(__name__)
settings = get_settings()


# ============================================================
# SEMANTIC CHUNKER
# Runs AFTER hierarchical chunker
# Splits oversized chunks using semantic similarity
# Preserves all metadata from parent chunk
# ============================================================
def apply_semantic_chunking(chunks: list[dict]) -> list[dict]:
    """
    Main entry point.
    Takes hierarchically structured chunks.
    Splits any chunk that exceeds size threshold
    using Chonkie semantic chunker.
    Preserves all metadata on split chunks.
    """
    if not chunks:
        return []

    logger.info(f"Applying semantic chunking to {len(chunks)} chunks")

    # Initialize Chonkie semantic chunker
    chunker = _get_chunker()

    final_chunks = []
    split_count = 0

    for chunk in chunks:
        content = chunk.get("content", "")
        chunk_type = chunk.get("chunk_type", "text")

        # --- Skip types that should not be split ---
        if chunk_type in ("image", "parent"):
            final_chunks.append(chunk)
            continue

        # --- Skip short chunks — no need to split ---
        if len(content) <= settings.chunk_size * 4:
            final_chunks.append(chunk)
            continue

        # --- Split oversized chunks ---
        try:
            split_chunks = _split_chunk(
                chunk=chunk,
                chunker=chunker,
                start_index=len(final_chunks)
            )

            if split_chunks and len(split_chunks) > 1:
                final_chunks.extend(split_chunks)
                split_count += 1
                logger.debug(
                    f"Split chunk {chunk.get('chunk_id')} "
                    f"into {len(split_chunks)} parts"
                )
            else:
                # Split failed or returned single chunk — keep original
                final_chunks.append(chunk)

        except Exception as e:
            logger.warning(
                f"Semantic split failed for chunk "
                f"{chunk.get('chunk_id')}: {e} — keeping original"
            )
            final_chunks.append(chunk)

    logger.info(
        f"Semantic chunking complete — "
        f"{split_count} chunks split, "
        f"total: {len(final_chunks)}"
    )
    return final_chunks


# ============================================================
# CHONKIE CHUNKER INIT
# ============================================================

def _split_chunk(chunk: dict, chunker, start_index: int) -> list:
    if chunker is None:
        return [chunk]

    content = chunk.get("content", "")
    if len(content) < 100:
        return [chunk]

    try:
        split_results = chunker.chunk(content)
        if not split_results or len(split_results) <= 1:
            return [chunk]

        split_chunks = []
        for i, split in enumerate(split_results):
            # Handle both old and new Chonkie API
            if hasattr(split, 'text'):
                split_text = split.text
            elif hasattr(split, 'content'):
                split_text = split.content
            else:
                split_text = str(split)

            if not split_text or len(split_text.strip()) < 20:
                continue

            new_chunk = {
                **chunk,
                "chunk_id":          f"{chunk.get('chunk_id')}_part_{i}",
                "content":           split_text.strip(),
                "chunk_index":       start_index + i,
                "char_count":        len(split_text.strip()),
                "is_split":          True,
                "original_chunk_id": chunk.get("chunk_id"),
            }
            split_chunks.append(new_chunk)

        logger.debug(f"Split into {len(split_chunks)} parts")
        return split_chunks if split_chunks else [chunk]

    except Exception as e:
        logger.error(f"Split error: {e}")
        return [chunk]
    


def _get_chunker():
    try:
        from chonkie import RecursiveChunker, RecursiveRules

        chunker = RecursiveChunker(
            chunk_size=512,
            rules=RecursiveRules()  # default rules: paragraph → sentence → word
        )
        logger.info("RecursiveChunker initialized — no model needed ✅")
        return chunker

    except Exception as e:
        logger.warning(f"RecursiveChunker failed: {e} — trying TokenChunker")

        try:
            from chonkie import TokenChunker
            chunker = TokenChunker(
                chunk_size=512,
                chunk_overlap=64
            )
            logger.info("TokenChunker initialized as fallback ✅")
            return chunker

        except Exception as e2:
            logger.error(f"All chunkers failed: {e2}")
            return None
    

# ============================================================
# SPLIT SINGLE CHUNK
# ============================================================
def apply_semantic_chunking(chunks: list) -> list:
    if not chunks:
        return []

    logger.info(f"Applying semantic chunking to {len(chunks)} chunks")
    chunker = _get_chunker()

    final_chunks = []
    split_count = 0

    for chunk in chunks:
        content = chunk.get("content", "")
        chunk_type = chunk.get("chunk_type", "text")

        # Skip image and parent chunks
        if chunk_type in ("image", "parent"):
            final_chunks.append(chunk)
            continue

        # Only split chunks larger than chunk_size
        if len(content) <= settings.chunk_size * 4:  # ~2048 chars
            final_chunks.append(chunk)
            continue

        # Split oversized chunks
        split = _split_chunk(chunk, chunker, len(final_chunks))
        if len(split) > 1:
            split_count += 1
        final_chunks.extend(split)

    logger.info(
        f"Semantic chunking complete — "
        f"{split_count} chunks split, total: {len(final_chunks)}"
    )
    return final_chunks
# ============================================================
# FULL CHUNKING PIPELINE
# Called after parsers + hierarchical chunker
# ============================================================
def run_chunking_pipeline(raw_chunks: list[dict]) -> list[dict]:
    """
    Runs complete chunking pipeline in order:
    1. Hierarchical chunker — builds parent/child tree
    2. Semantic chunker    — splits oversized chunks

    This is the single function called by ingestion pipeline.
    """
    from chunking.hierarchical_chunker import build_hierarchy

    if not raw_chunks:
        logger.warning("No chunks to process")
        return []

    logger.info(f"Starting chunking pipeline with {len(raw_chunks)} raw chunks")

    # Step 1 — hierarchy
    hierarchical_chunks = build_hierarchy(raw_chunks)
    logger.info(f"After hierarchy: {len(hierarchical_chunks)} chunks")

    # Step 2 — semantic splitting
    final_chunks = apply_semantic_chunking(hierarchical_chunks)
    logger.info(f"After semantic chunking: {len(final_chunks)} chunks")

    return final_chunks