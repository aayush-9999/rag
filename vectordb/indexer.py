import uuid
import asyncio
from utils.logger import get_logger
from config.settings import get_settings
from vectordb.client import (
    get_qdrant_client,
    CHUNKS_COLLECTION,
    PAGES_COLLECTION
)

logger = get_logger(__name__)
settings = get_settings()


# ============================================================
# INDEXER
# Takes fully processed chunks (parsed + chunked + embedded)
# Stores everything into Qdrant with correct vector format
# ============================================================

# ============================================================
# MAIN INDEX FUNCTION
# ============================================================
async def index_chunks(chunks: list[dict]) -> dict:
    """
    Main entry point.
    Takes chunks with all vectors attached.
    Stores into Qdrant chunks collection.
    Returns indexing summary.
    """
    if not chunks:
        logger.warning("No chunks to index")
        return {"indexed": 0, "failed": 0}

    logger.info(f"Indexing {len(chunks)} chunks into Qdrant")

    client = get_qdrant_client()

    # Separate chunks by type
    text_chunks  = []
    image_chunks = []

    for chunk in chunks:
        if chunk.get("chunk_type") == "image" or chunk.get("needs_colpali"):
            image_chunks.append(chunk)
        else:
            text_chunks.append(chunk)

    indexed = 0
    failed  = 0

    # Index text chunks in batches
    if text_chunks:
        text_indexed, text_failed = await asyncio.to_thread(
            _index_text_chunks_batch,
            client,
            text_chunks
        )
        indexed += text_indexed
        failed  += text_failed

    # Index image chunks
    if image_chunks:
        img_indexed, img_failed = await asyncio.to_thread(
            _index_image_chunks_batch,
            client,
            image_chunks
        )
        indexed += img_indexed
        failed  += img_failed

    logger.info(f"Indexing complete — indexed: {indexed}, failed: {failed}")

    return {
        "indexed": indexed,
        "failed":  failed,
        "total":   len(chunks)
    }


# ============================================================
# INDEX TEXT CHUNKS
# ============================================================
def _index_text_chunks_batch(
    client,
    chunks: list[dict],
    batch_size: int = 64
) -> tuple[int, int]:
    """
    Indexes text/table/heading/parent chunks.
    Each point has:
        dense vector  → bge-m3
        sparse vector → BM25
        payload       → all chunk metadata
    """
    from qdrant_client.models import PointStruct, SparseVector

    indexed = 0
    failed  = 0

    # Process in batches
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start:start + batch_size]
        points = []

        for chunk in batch:
            try:
                dense_vector  = chunk.get("dense_vector")
                sparse_vector = chunk.get("sparse_vector", {})

                # Skip chunks with no vectors
                if not dense_vector:
                    logger.warning(
                        f"No dense vector for chunk "
                        f"{chunk.get('chunk_id')} — skipping"
                    )
                    failed += 1
                    continue

                # Build payload — everything except vectors
                payload = _build_payload(chunk)

                # Build point
                point = PointStruct(
                    id=_get_point_id(chunk),
                    vector={
                        "dense": dense_vector,
                    },
                    payload=payload
                )

                # Add sparse vector if available
                if sparse_vector:
                    indices = list(sparse_vector.keys())
                    values  = list(sparse_vector.values())

                    point.vector["sparse"] = SparseVector(
                        indices=[int(i) for i in indices],
                        values=[float(v) for v in values]
                    )

                points.append(point)

            except Exception as e:
                logger.error(
                    f"Failed to build point for chunk "
                    f"{chunk.get('chunk_id')}: {e}"
                )
                failed += 1
                continue

        # Upload batch to Qdrant
        if points:
            try:
                client.upsert(
                    collection_name=CHUNKS_COLLECTION,
                    points=points,
                    wait=True   # wait for indexing to complete
                )
                indexed += len(points)
                logger.debug(
                    f"Indexed batch {start}:{start + len(batch)} "
                    f"— {len(points)} points"
                )

            except Exception as e:
                logger.error(f"Batch upload failed: {e}")
                failed += len(points)

    return indexed, failed


# ============================================================
# INDEX IMAGE CHUNKS
# ============================================================
def _index_image_chunks_batch(
    client,
    chunks: list[dict],
    batch_size: int = 16   # smaller batch — image payloads are large
) -> tuple[int, int]:
    """
    Indexes image chunks.
    Each point has:
        dense vector  → bge-m3 (from OCR text)
        sparse vector → BM25 (from OCR text)
        payload       → chunk metadata + ColPali patch vectors stored in payload
    Note: ColPali multi-vectors stored in payload not as named vector
    Qdrant doesn't support variable length multi-vectors natively
    So we store ColPali patch vectors in payload for MaxSim scoring
    """
    from qdrant_client.models import PointStruct, SparseVector

    indexed = 0
    failed  = 0

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start:start + batch_size]
        points = []

        for chunk in batch:
            try:
                dense_vector   = chunk.get("dense_vector")
                sparse_vector  = chunk.get("sparse_vector", {})
                image_vectors  = chunk.get("image_vectors")  # ColPali patches

                # Build payload
                payload = _build_payload(chunk)

                # Store ColPali patches in payload
                if image_vectors:
                    payload["colpali_vectors"]  = image_vectors
                    payload["colpali_patch_count"] = len(image_vectors)

                # Build point — use dense if available, else zero vector
                if dense_vector:
                    vec = {"dense": dense_vector}
                else:
                    # Pure image with no OCR — use zero vector as placeholder
                    from vectordb.client import BGE_M3_DIM
                    vec = {"dense": [0.0] * BGE_M3_DIM}
                    payload["no_text_vector"] = True

                # Add sparse if available
                if sparse_vector:
                    indices = list(sparse_vector.keys())
                    values  = list(sparse_vector.values())
                    vec["sparse"] = SparseVector(
                        indices=[int(i) for i in indices],
                        values=[float(v) for v in values]
                    )

                point = PointStruct(
                    id=_get_point_id(chunk),
                    vector=vec,
                    payload=payload
                )
                points.append(point)

            except Exception as e:
                logger.error(
                    f"Failed to build image point "
                    f"{chunk.get('chunk_id')}: {e}"
                )
                failed += 1
                continue

        if points:
            try:
                client.upsert(
                    collection_name=CHUNKS_COLLECTION,
                    points=points,
                    wait=True
                )
                indexed += len(points)
                logger.debug(f"Indexed {len(points)} image chunks")

            except Exception as e:
                logger.error(f"Image batch upload failed: {e}")
                failed += len(points)

    return indexed, failed


# ============================================================
# INDEX PAGE SUMMARIES
# ============================================================
async def index_page_summaries(
    file_metadata: dict,
    chunks: list[dict]
) -> None:
    """
    Builds and indexes page level summaries.
    One point per page — summarizes what's on each page.
    Used for "which page has what" queries.
    """
    from qdrant_client.models import PointStruct
    from embedding.text_embedder import embed_text

    logger.info("Indexing page summaries")

    client = get_qdrant_client()

    # Group chunks by page
    page_map: dict[int, list[dict]] = {}
    for chunk in chunks:
        page_num = chunk.get("page_number")
        if page_num is None:
            continue
        if page_num not in page_map:
            page_map[page_num] = []
        page_map[page_num].append(chunk)

    if not page_map:
        logger.info("No page numbers found — skipping page summaries")
        return

    points = []

    for page_num, page_chunks in page_map.items():
        try:
            # Build page summary text
            summary = _build_page_summary(
                page_num=page_num,
                chunks=page_chunks,
                file_metadata=file_metadata
            )

            # Embed summary
            vector = await embed_text(summary)
            if not vector:
                continue

            # Build payload
            chunk_types = list({c.get("chunk_type") for c in page_chunks})
            sections    = list({
                c.get("section_h1") for c in page_chunks
                if c.get("section_h1")
            })

            payload = {
                "doc_id":       file_metadata.get("file_hash"),
                "file_name":    file_metadata.get("file_name"),
                "file_type":    file_metadata.get("file_type"),
                "file_hash":    file_metadata.get("file_hash"),
                "page_number":  page_num,
                "summary":      summary,
                "chunk_types":  chunk_types,
                "sections":     sections,
                "chunk_count":  len(page_chunks),
                "has_tables":   "table" in chunk_types,
                "has_images":   "image" in chunk_types,
            }

            point = PointStruct(
                id=str(uuid.uuid4()),
                vector=vector,
                payload=payload
            )
            points.append(point)

        except Exception as e:
            logger.error(f"Failed to build page summary for page {page_num}: {e}")
            continue

    if points:
        await asyncio.to_thread(
            client.upsert,
            collection_name=PAGES_COLLECTION,
            points=points,
            wait=True
        )
        logger.info(f"Indexed {len(points)} page summaries")


# ============================================================
# DELETE DOCUMENT
# ============================================================
async def delete_document(file_hash: str) -> dict:
    """
    Deletes all chunks and page summaries for a document.
    Called when user deletes a document from the system.
    """
    from qdrant_client.models import Filter, FieldCondition, MatchValue

    client = get_qdrant_client()

    filter_condition = Filter(
        must=[
            FieldCondition(
                key="file_hash",
                match=MatchValue(value=file_hash)
            )
        ]
    )

    chunks_deleted = 0
    pages_deleted  = 0

    try:
        result = await asyncio.to_thread(
            client.delete,
            collection_name=CHUNKS_COLLECTION,
            points_selector=filter_condition,
            wait=True
        )
        chunks_deleted = result.result if result else 0
        logger.info(f"Deleted chunks for file_hash: {file_hash}")

    except Exception as e:
        logger.error(f"Failed to delete chunks: {e}")

    try:
        result = await asyncio.to_thread(
            client.delete,
            collection_name=PAGES_COLLECTION,
            points_selector=filter_condition,
            wait=True
        )
        pages_deleted = result.result if result else 0
        logger.info(f"Deleted page summaries for file_hash: {file_hash}")

    except Exception as e:
        logger.error(f"Failed to delete page summaries: {e}")

    return {
        "file_hash":     file_hash,
        "chunks_deleted": chunks_deleted,
        "pages_deleted":  pages_deleted
    }


# ============================================================
# HELPERS
# ============================================================
def _get_point_id(chunk: dict) -> str:
    """
    Generates stable UUID from chunk_id.
    Same chunk always gets same UUID — safe to upsert.
    """
    chunk_id = chunk.get("chunk_id", str(uuid.uuid4()))
    # Generate deterministic UUID from chunk_id string
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk_id))


def _build_payload(chunk: dict) -> dict:
    """
    Builds Qdrant payload from chunk dict.
    Excludes vector fields — those go in vector param.
    Excludes large binary data.
    """
    exclude_keys = {
        "dense_vector",
        "sparse_vector",
        "image_vectors",
        "colpali_vectors",
    }

    payload = {
        k: v for k, v in chunk.items()
        if k not in exclude_keys
        and v is not None
        and not isinstance(v, (bytes, bytearray))
    }

    return payload


def _build_page_summary(
    page_num: int,
    chunks: list[dict],
    file_metadata: dict
) -> str:
    """
    Builds natural language summary of a page.
    Used for page level search.
    """
    file_name  = file_metadata.get("file_name", "document")
    chunk_types = [c.get("chunk_type") for c in chunks]
    sections   = [
        c.get("section_h1") for c in chunks
        if c.get("section_h1")
    ]

    lines = [f"Page {page_num} of {file_name}."]

    if sections:
        unique_sections = list(dict.fromkeys(sections))
        lines.append(f"Sections: {', '.join(unique_sections)}.")

    if "table" in chunk_types:
        lines.append("Contains tables.")
    if "image" in chunk_types:
        lines.append("Contains images or figures.")

    # Add first text chunk content as context
    text_chunks = [
        c for c in chunks
        if c.get("chunk_type") == "text"
    ]
    if text_chunks:
        first_text = text_chunks[0].get("content", "")[:200]
        lines.append(f"Content preview: {first_text}")

    return " ".join(lines)
# ```

# ---

# ## Key Things to Understand
# ```
# upsert not insert       →  safe to re-index same document
#                             upsert = update if exists, insert if not
#                             no duplicate points on re-upload

# wait=True               →  waits for Qdrant to finish indexing
#                             slower but consistent
#                             without this — search may miss new points

# ColPali in payload      →  Qdrant doesn't support variable length
#                             multi-vectors as named vectors natively
#                             so ColPali patch vectors stored in payload
#                             MaxSim scoring done at retrieval time

# _get_point_id()         →  deterministic UUID from chunk_id
#                             uuid5 always gives same UUID for same input
#                             safe to upsert — no duplicates

# _build_payload()        →  strips vector fields from payload
#                             vectors go in vector param not payload
#                             also strips binary data

# page summaries          →  separate collection
#                             one point per page
#                             enables "which page has X" queries
#                             without scanning all chunks

# delete_document()       →  filter by file_hash
#                             deletes from both collections
#                             clean removal — no orphan chunks