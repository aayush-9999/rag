import asyncio
from utils.logger import get_logger
from config.settings import get_settings
from vectordb.client import get_qdrant_client, CHUNKS_COLLECTION, PAGES_COLLECTION

logger = get_logger(__name__)
settings = get_settings()


async def search(query: str, top_k: int = None, filters: dict = None, search_mode: str = "hybrid") -> list:
    top_k = top_k or settings.retrieval_top_k_fetch

    if search_mode == "image":
        return []

    results = await _hybrid_search(query, top_k, filters)
    results = [r for r in results if r and r.get("chunk_id")]

    # Contact info boost
    query_lower = query.lower()
    if any(w in query_lower for w in ["email", "phone", "mobile", "contact", "gmail", "number", "linkedin", "mail"]):
        contact_results = await _search_contact_info(filters)
        contact_results = [r for r in contact_results if r and r.get("chunk_id")]
        seen = set()
        merged = []
        for r in contact_results + results:
            cid = r.get("chunk_id")
            if cid and cid not in seen:
                seen.add(cid)
                merged.append(r)
        return merged[:top_k]

    return results


async def _search_contact_info(filters: dict = None) -> list:
    try:
        client = get_qdrant_client()
        results, _ = await asyncio.to_thread(
            client.scroll,
            collection_name=CHUNKS_COLLECTION,
            scroll_filter=_build_filter(filters) if filters else None,
            limit=30,
            with_payload=True,
            with_vectors=False
        )
        contact_chunks = []
        for point in results:
            payload = point.payload or {}
            content = payload.get("content", "")
            if any(w in content.lower() for w in ["@", "gmail", "email", "phone", "mobile", "linkedin", "contact", "tel"]):
                contact_chunks.append(_format_result(point))
        logger.info(f"Contact scroll found: {len(contact_chunks)} chunks")
        return contact_chunks
    except Exception as e:
        logger.error(f"Contact search failed: {e}")
        return []


async def _hybrid_search(query: str, top_k: int, filters: dict = None) -> list:
    from embedding.text_embedder import embed_text
    from embedding.sparse_embedder import embed_sparse_query
    from qdrant_client.models import SparseVector

    client = get_qdrant_client()
    dense_vector = await embed_text(query)
    sparse_vector = embed_sparse_query(query)
    qdrant_filter = _build_filter(filters) if filters else None

    # Dense search
    try:
        dense_results = await asyncio.to_thread(
            client.query_points,
            collection_name=CHUNKS_COLLECTION,
            query=dense_vector,
            using="dense",
            query_filter=qdrant_filter,
            limit=top_k,
            with_payload=True
        )
        dense_results = dense_results.points
        logger.info(f"Dense results: {len(dense_results)}")
    except Exception as e:
        logger.error(f"Dense search failed: {e}")
        dense_results = []

    # Sparse search
    try:
        sparse_indices = [int(k) for k in sparse_vector.keys()]
        sparse_values = list(sparse_vector.values())
        sparse_results = await asyncio.to_thread(
            client.query_points,
            collection_name=CHUNKS_COLLECTION,
            query=SparseVector(indices=sparse_indices, values=sparse_values),
            using="sparse",
            query_filter=qdrant_filter,
            limit=top_k,
            with_payload=True
        )
        sparse_results = sparse_results.points
        logger.info(f"Sparse results: {len(sparse_results)}")
    except Exception as e:
        logger.error(f"Sparse search failed: {e}")
        sparse_results = []

    merged = _reciprocal_rank_fusion(dense_results, sparse_results, k=60)
    results = [_format_result(r) for r in merged[:top_k]]
    return [r for r in results if r.get("chunk_id")]


def _reciprocal_rank_fusion(dense_results, sparse_results, k: int = 60) -> list:
    scores = {}
    all_points = {}
    for rank, point in enumerate(dense_results):
        pid = str(point.id)
        scores[pid] = scores.get(pid, 0) + 1 / (k + rank + 1)
        all_points[pid] = point
    for rank, point in enumerate(sparse_results):
        pid = str(point.id)
        scores[pid] = scores.get(pid, 0) + 1 / (k + rank + 1)
        all_points[pid] = point
    sorted_ids = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)
    results = []
    for pid in sorted_ids:
        point = all_points[pid]
        point.score = scores[pid]
        results.append(point)
    return results


def _build_filter(filters: dict = None):
    if not filters:
        return None
    from qdrant_client.models import Filter, FieldCondition, MatchValue, MatchAny, Range
    conditions = []
    for key, value in filters.items():
        if value is None:
            continue
        try:
            if isinstance(value, dict):
                range_params = {k: v for k, v in value.items() if k in ("gte", "lte", "gt", "lt")}
                conditions.append(FieldCondition(key=key, range=Range(**range_params)))
            elif isinstance(value, list):
                conditions.append(FieldCondition(key=key, match=MatchAny(any=value)))
            else:
                conditions.append(FieldCondition(key=key, match=MatchValue(value=value)))
        except Exception as e:
            logger.warning(f"Filter build failed for {key}: {e}")
    return Filter(must=conditions) if conditions else None


def _format_result(point) -> dict:
    if point is None:
        return {}
    payload = point.payload or {}
    return {
        "id":              str(point.id),
        "score":           getattr(point, "score", 0.0),
        "rrf_score":       getattr(point, "score", 0.0),
        "content":         payload.get("content", ""),
        "chunk_type":      payload.get("chunk_type", "text"),
        "chunk_id":        payload.get("chunk_id", ""),
        "file_name":       payload.get("file_name"),
        "file_type":       payload.get("file_type"),
        "file_hash":       payload.get("file_hash"),
        "page_number":     payload.get("page_number"),
        "section_h1":      payload.get("section_h1"),
        "section_h2":      payload.get("section_h2"),
        "section_h3":      payload.get("section_h3"),
        "parent_chunk_id": payload.get("parent_chunk_id"),
        "image_path":      payload.get("image_path"),
        "upload_timestamp": payload.get("upload_timestamp"),
    }


async def fetch_chunk_by_id(chunk_id: str) -> dict | None:
    try:
        import uuid as uuid_mod
        client = get_qdrant_client()
        point_id = str(uuid_mod.uuid5(uuid_mod.NAMESPACE_DNS, chunk_id))
        results = await asyncio.to_thread(
            client.retrieve,
            collection_name=CHUNKS_COLLECTION,
            ids=[point_id],
            with_payload=True
        )
        if results:
            return _format_result(results[0])
        return None
    except Exception as e:
        logger.error(f"Fetch chunk failed: {e}")
        return None


async def search_pages(query: str, file_name: str = None, top_k: int = 5) -> list:
    try:
        from embedding.text_embedder import embed_text
        client = get_qdrant_client()
        vector = await embed_text(query)
        results = await asyncio.to_thread(
            client.query_points,
            collection_name=PAGES_COLLECTION,
            query=vector,
            using="dense",
            limit=top_k,
            with_payload=True
        )
        return [_format_result(r) for r in results.points]
    except Exception as e:
        logger.error(f"Page search failed: {e}")
        return []


async def list_documents() -> list:
    try:
        client = get_qdrant_client()
        all_points, _ = await asyncio.to_thread(
            client.scroll,
            collection_name=CHUNKS_COLLECTION,
            limit=10000,
            with_payload=True,
            with_vectors=False
        )
        docs = {}
        for point in all_points:
            payload = point.payload or {}
            file_hash = payload.get("file_hash")
            if not file_hash or file_hash in docs:
                continue
            docs[file_hash] = {
                "file_name":        payload.get("file_name"),
                "file_type":        payload.get("file_type"),
                "file_size_kb":     payload.get("file_size_kb"),
                "file_hash":        file_hash,
                "upload_timestamp": payload.get("upload_timestamp"),
                "total_pages":      payload.get("total_pages"),
                "has_tables":       payload.get("has_tables"),
                "has_images":       payload.get("has_images"),
            }
        return list(docs.values())
    except Exception as e:
        logger.error(f"List documents failed: {e}")
        return []
