import asyncio
import re
from utils.logger import get_logger
from config.settings import get_settings

logger = get_logger(__name__)
settings = get_settings()


async def run_hybrid_search(
    query: str,
    top_k: int = None,
    filters: dict = None,
    include_images: bool = True
) -> list:
    top_k = top_k or settings.retrieval_top_k_fetch
    logger.info(f"Running hybrid search — query: {query[:50]}...")

    if not filters:
        filters = await _extract_filters_from_query(query)
        if filters:
            logger.info(f"Auto-extracted filters: {filters}")

    text_results = await _run_text_search(query, top_k, filters)
    logger.info(
        f"Hybrid search complete — "
        f"text: {len(text_results)}, images: 0, merged: {len(text_results)}"
    )
    return text_results


async def _run_text_search(
    query: str,
    top_k: int,
    filters: dict = None
) -> list:
    from vectordb.searcher import search
    try:
        results = await search(
            query=query,
            top_k=top_k,
            filters=filters,
            search_mode="hybrid"
        )
        return results if results else []
    except Exception as e:
        logger.error(f"Text search failed: {e}")
        return []


async def _extract_filters_from_query(query: str) -> dict:
    filters = {}
    query_lower = query.lower()

    page_match = re.search(r"(?:page|pg|p\.?)\s*(\d+)", query_lower)
    if page_match:
        filters["page_number"] = int(page_match.group(1))

    if any(w in query_lower for w in ["table", "tables", "tabular"]):
        filters["chunk_type"] = "table"

    return filters


async def search_with_filters(
    query: str,
    file_name: str = None,
    file_type: str = None,
    chunk_type: str = None,
    page_number: int = None,
    top_k: int = None
) -> list:
    filters = {}
    if file_name: filters["file_name"] = file_name
    if file_type: filters["file_type"] = file_type
    if chunk_type: filters["chunk_type"] = chunk_type
    if page_number: filters["page_number"] = page_number
    return await run_hybrid_search(query=query, top_k=top_k, filters=filters)