import asyncio
from utils.logger import get_logger
from config.settings import get_settings

logger = get_logger(__name__)
settings = get_settings()


async def rerank(query: str, results: list, top_k: int = None) -> list:
    top_k = top_k or settings.retrieval_top_k_rerank
    if not results:
        return []
    logger.info(f"Reranking {len(results)} results → top {top_k}")
    for r in results:
        r["rerank_score"] = r.get("rrf_score", 0)
    results.sort(key=lambda x: x.get("rerank_score", 0), reverse=True)
    logger.info(f"Rerank complete — final: {min(top_k, len(results))}")
    return results[:top_k]


async def run_rerank_pipeline(query: str, results: list, top_k: int = None) -> list:
    return await rerank(query, results, top_k)