from utils.logger import get_logger
from config.settings import get_settings

logger = get_logger(__name__)
settings = get_settings()


# ============================================================
# QDRANT CLIENT
# Single connection, reused everywhere
# Sets up all collections on first run
# ============================================================

# Module level client cache
_client = None


# ============================================================
# COLLECTION NAMES
# ============================================================
CHUNKS_COLLECTION = settings.qdrant_collection_chunks   # rag_chunks
PAGES_COLLECTION  = settings.qdrant_collection_pages    # rag_pages


# ============================================================
# VECTOR DIMENSIONS
# ============================================================
BGE_M3_DIM    = 768   # bge-m3 dense vector dimension
COLPALI_DIM   = 128    # ColPali patch vector dimension


# ============================================================
# GET CLIENT
# ============================================================
def get_qdrant_client():
    """
    Returns cached Qdrant client.
    Connects on first call, reuses after.
    """
    global _client

    if _client is not None:
        return _client

    try:
        from qdrant_client import QdrantClient

        _client = QdrantClient(
            host=settings.qdrant_host,
            port=settings.qdrant_port,
            timeout=30
        )

        # Test connection
        _client.get_collections()
        logger.info(
            f"Qdrant connected — "
            f"{settings.qdrant_host}:{settings.qdrant_port}"
        )
        return _client

    except Exception as e:
        logger.error(f"Qdrant connection failed: {e}")
        raise


# ============================================================
# SETUP COLLECTIONS
# Called once at startup
# ============================================================
def setup_collections() -> None:
    """
    Creates Qdrant collections if they don't exist.
    Sets up named vectors for multi-vector storage.
    Safe to call multiple times — checks before creating.
    """
    client = get_qdrant_client()

    _setup_chunks_collection(client)
    _setup_pages_collection(client)

    logger.info("All Qdrant collections ready")


def _setup_chunks_collection(client) -> None:
    """
    Main chunks collection.
    Named vectors:
        dense  → bge-m3 text embeddings
        image  → ColPali patch embeddings (multi-vector)
    Sparse vectors:
        sparse → BM25 keyword vectors
    """
    from qdrant_client.models import (
        VectorParams,
        Distance,
        SparseVectorParams,
        SparseIndexParams,
        HnswConfigDiff,
        PayloadSchemaType
    )

    existing = [
        c.name for c in client.get_collections().collections
    ]

    if CHUNKS_COLLECTION in existing:
        logger.info(f"Collection already exists: {CHUNKS_COLLECTION}")
        return

    try:
        client.create_collection(
            collection_name=CHUNKS_COLLECTION,

            # Named dense vectors
            vectors_config={
                "dense": VectorParams(
                    size=BGE_M3_DIM,
                    distance=Distance.COSINE,
                    hnsw_config=HnswConfigDiff(
                        m=16,               # connections per node
                        ef_construct=100,   # build time accuracy
                    )
                ),
            },

            # Sparse vectors for BM25
            sparse_vectors_config={
                "sparse": SparseVectorParams(
                    index=SparseIndexParams(
                        on_disk=False    # keep in RAM for speed
                    )
                )
            },
        )

        # Create payload indexes for fast filtering
        _create_payload_indexes(client, CHUNKS_COLLECTION)

        logger.info(f"Created collection: {CHUNKS_COLLECTION}")

    except Exception as e:
        logger.error(f"Failed to create chunks collection: {e}")
        raise


def _setup_pages_collection(client) -> None:
    """
    Page index collection.
    Stores page level summaries for fast page lookup.
    Single dense vector per page.
    """
    from qdrant_client.models import VectorParams, Distance

    existing = [
        c.name for c in client.get_collections().collections
    ]

    if PAGES_COLLECTION in existing:
        logger.info(f"Collection already exists: {PAGES_COLLECTION}")
        return

    try:
        client.create_collection(
            collection_name=PAGES_COLLECTION,
            vectors_config=VectorParams(
                size=BGE_M3_DIM,
                distance=Distance.COSINE,
            )
        )

        # Page collection indexes
        _create_page_indexes(client, PAGES_COLLECTION)

        logger.info(f"Created collection: {PAGES_COLLECTION}")

    except Exception as e:
        logger.error(f"Failed to create pages collection: {e}")
        raise


# ============================================================
# PAYLOAD INDEXES — for fast metadata filtering
# ============================================================
def _create_payload_indexes(client, collection_name: str) -> None:
    """
    Creates payload indexes on chunk metadata fields.
    Without indexes — filtering scans all vectors (slow).
    With indexes — filtering is O(log n) (fast).
    """
    from qdrant_client.models import PayloadSchemaType

    indexes = [
        ("file_name",    PayloadSchemaType.KEYWORD),
        ("file_type",    PayloadSchemaType.KEYWORD),
        ("chunk_type",   PayloadSchemaType.KEYWORD),
        ("file_hash",    PayloadSchemaType.KEYWORD),
        ("page_number",  PayloadSchemaType.INTEGER),
        ("section_h1",   PayloadSchemaType.KEYWORD),
        ("section_h2",   PayloadSchemaType.KEYWORD),
        ("section_h3",   PayloadSchemaType.KEYWORD),
        ("has_tables",   PayloadSchemaType.BOOL),
        ("has_images",   PayloadSchemaType.BOOL),
        ("upload_timestamp", PayloadSchemaType.KEYWORD),
    ]

    for field_name, field_type in indexes:
        try:
            client.create_payload_index(
                collection_name=collection_name,
                field_name=field_name,
                field_schema=field_type
            )
            logger.debug(f"Created payload index: {field_name}")
        except Exception as e:
            logger.warning(f"Index already exists or failed: {field_name} — {e}")


def _create_page_indexes(client, collection_name: str) -> None:
    """
    Creates payload indexes for page collection.
    """
    from qdrant_client.models import PayloadSchemaType

    indexes = [
        ("doc_id",      PayloadSchemaType.KEYWORD),
        ("file_name",   PayloadSchemaType.KEYWORD),
        ("page_number", PayloadSchemaType.INTEGER),
        ("file_hash",   PayloadSchemaType.KEYWORD),
    ]

    for field_name, field_type in indexes:
        try:
            client.create_payload_index(
                collection_name=collection_name,
                field_name=field_name,
                field_schema=field_type
            )
            logger.debug(f"Created page index: {field_name}")
        except Exception as e:
            logger.warning(f"Page index failed: {field_name} — {e}")


# ============================================================
# COLLECTION INFO — health check
# ============================================================
def get_collection_info() -> dict:
    """
    Returns info about both collections.
    Used for health check endpoint.
    """
    client = get_qdrant_client()

    info = {}

    for name in [CHUNKS_COLLECTION, PAGES_COLLECTION]:
        try:
            col = client.get_collection(name)
            info[name] = {
                "status":       col.status,
                "vector_count": col.vectors_count,
                "points_count": col.points_count,
            }
        except Exception as e:
            info[name] = {"error": str(e)}

    return info


# ============================================================
# DELETE COLLECTION — for testing/reset
# ============================================================
def delete_all_collections() -> None:
    """
    Deletes all collections.
    USE WITH CAUTION — irreversible.
    Only for dev/testing reset.
    """
    client = get_qdrant_client()

    for name in [CHUNKS_COLLECTION, PAGES_COLLECTION]:
        try:
            client.delete_collection(name)
            logger.warning(f"Deleted collection: {name}")
        except Exception as e:
            logger.error(f"Failed to delete collection {name}: {e}")