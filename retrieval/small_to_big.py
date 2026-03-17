import asyncio
from utils.logger import get_logger
from config.settings import get_settings

logger = get_logger(__name__)
settings = get_settings()


async def expand_to_parents(results: list, include_siblings: bool = False) -> list:
    if not results:
        return []
    logger.info(f"Expanding {len(results)} chunks to parents")
    expanded = []
    seen_ids = set()
    for result in results:
        chunk_id = result.get("chunk_id")
        parent_id = result.get("parent_chunk_id")
        chunk_type = result.get("chunk_type")
        if chunk_id and chunk_id not in seen_ids:
            seen_ids.add(chunk_id)
            result["is_child"] = True
            expanded.append(result)
        if chunk_type in ("parent", "heading") or not parent_id:
            continue
        if parent_id not in seen_ids:
            parent = await _fetch_parent(parent_id)
            if parent:
                seen_ids.add(parent_id)
                parent["is_parent"] = True
                expanded.append(parent)
    logger.info(f"Small-to-big expansion complete — input: {len(results)}, expanded: {len(expanded)}")
    return expanded


async def _fetch_parent(parent_id: str):
    try:
        from vectordb.searcher import fetch_chunk_by_id
        return await fetch_chunk_by_id(parent_id)
    except Exception as e:
        logger.error(f"Failed to fetch parent: {e}")
        return None


def build_context_window(expanded_results: list, max_tokens: int = 6000) -> tuple:
    from utils.token_counter import count_tokens
    from chunking.hierarchical_chunker import format_citation
    context_parts = []
    used_chunks = []
    total_tokens = 0
    sorted_results = _sort_for_context(expanded_results)
    for result in sorted_results:
        content = result.get("content", "")
        chunk_type = result.get("chunk_type", "text")
        citation = format_citation(result)
        if not content or content == "[IMAGE]":
            continue
        chunk_text = _format_chunk_for_context(
            content, chunk_type, citation, result.get("is_parent", False))
        chunk_tokens = count_tokens(chunk_text)
        if total_tokens + chunk_tokens > max_tokens:
            break
        context_parts.append(chunk_text)
        used_chunks.append(result)
        total_tokens += chunk_tokens
    context_str = "\n\n---\n\n".join(context_parts)
    logger.info(f"Context window built — chunks: {len(used_chunks)}, tokens: {total_tokens}")
    return context_str, used_chunks


def _format_chunk_for_context(content: str, chunk_type: str, citation: str,
                               is_parent: bool = False) -> str:
    if is_parent:
        header = f"[CONTEXT SECTION — {citation}]"
    elif chunk_type == "table":
        header = f"[TABLE — {citation}]"
    elif chunk_type == "image":
        header = f"[IMAGE — {citation}]"
    elif chunk_type == "heading":
        header = f"[HEADING — {citation}]"
    else:
        header = f"[SOURCE — {citation}]"
    return f"{header}\n{content}"


def _sort_for_context(results: list) -> list:
    priority = {"parent": 0, "heading": 1, "text": 2, "table": 3, "image": 4}
    return sorted(results, key=lambda x: (
        priority.get(x.get("chunk_type", "text"), 2),
        -x.get("rerank_score", 0)
    ))


def build_citations(used_chunks: list) -> list:
    from chunking.hierarchical_chunker import format_citation
    seen = set()
    citations = []
    for chunk in used_chunks:
        citation_str = format_citation(chunk)
        if citation_str in seen:
            continue
        seen.add(citation_str)
        citations.append({
            "citation_str": citation_str,
            "file_name": chunk.get("file_name"),
            "file_type": chunk.get("file_type"),
            "page_number": chunk.get("page_number"),
            "section_h1": chunk.get("section_h1"),
            "section_h2": chunk.get("section_h2"),
            "chunk_type": chunk.get("chunk_type"),
            "rerank_score": chunk.get("rerank_score"),
            "chunk_id": chunk.get("chunk_id"),
            "file_hash": chunk.get("file_hash"),
        })
    return citations


async def run_retrieval_pipeline(
    query: str,
    filters: dict = None,
    include_siblings: bool = False,
    max_context_tokens: int = 6000
) -> dict:
    from retrieval.hybrid_search import run_hybrid_search
    from retrieval.reranker import run_rerank_pipeline

    candidates = await run_hybrid_search(
        query=query,
        top_k=settings.retrieval_top_k_fetch,
        filters=filters
    )

    if not candidates:
        logger.warning("No candidates from hybrid search")
        return {"context": "", "citations": [], "chunks": []}

    reranked = await run_rerank_pipeline(
        query=query,
        results=candidates,
        top_k=settings.retrieval_top_k_rerank
    )

    expanded = await expand_to_parents(
        results=reranked,
        include_siblings=include_siblings
    )

    context_str, used_chunks = build_context_window(
        expanded_results=expanded,
        max_tokens=max_context_tokens
    )

    citations = build_citations(used_chunks)

    return {
        "context": context_str,
        "citations": citations,
        "chunks": used_chunks,
        "candidates": len(candidates),
        "reranked": len(reranked),
        "expanded": len(expanded),
    }   