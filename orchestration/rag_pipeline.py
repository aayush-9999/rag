import asyncio
from pathlib import Path
from utils.logger import get_logger
from config.settings import get_settings

logger = get_logger(__name__)
settings = get_settings()


# ============================================================
# RAG PIPELINE
# Complete ingestion pipeline — file to indexed chunks
# parse → chunk → embed → index → done
# Called by upload API endpoint
# ============================================================


# ============================================================
# MAIN INGESTION PIPELINE
# ============================================================
async def ingest_file(
    file_path: str | Path,
    user_id: str = "system",
    enrich_with_llm: bool = False
) -> dict:
    """
    Main ingestion entry point.
    Takes a file path — does everything.
    Returns ingestion summary.

    enrich_with_llm=True → uses Gemini to extract
    document metadata and generate page summaries.
    Slower but richer metadata.
    """
    path = Path(file_path)
    logger.info(f"Starting ingestion: {path.name}")

    result = {
        "file_name":  path.name,
        "success":    False,
        "stages":     {},
        "error":      None,
    }

    try:
        # ── Stage 1: Parse ──────────────────────────────────
        logger.info(f"[1/6] Parsing: {path.name}")
        parse_result = await _stage_parse(path)

        if not parse_result["success"]:
            result["error"] = parse_result["error"]
            result["stages"]["parse"] = "failed"
            return result

        raw_chunks    = parse_result["chunks"]
        file_metadata = parse_result["file_metadata"]
        result["stages"]["parse"] = f"ok — {len(raw_chunks)} chunks"

        # ── Stage 2: Chunk ──────────────────────────────────
        logger.info(f"[2/6] Chunking: {len(raw_chunks)} raw chunks")
        chunked = await _stage_chunk(raw_chunks)
        result["stages"]["chunk"] = f"ok — {len(chunked)} chunks"

        # ── Stage 3: Embed Text ─────────────────────────────
        logger.info(f"[3/6] Embedding text: {len(chunked)} chunks")
        chunked = await _stage_embed_text(chunked)
        result["stages"]["embed_text"] = "ok"

        # ── Stage 4: Embed Images ───────────────────────────
        image_count = sum(
            1 for c in chunked
            if c.get("chunk_type") == "image"
        )
        if image_count > 0:
            logger.info(f"[4/6] Embedding images: {image_count} chunks")
            chunked = await _stage_embed_images(chunked)
            result["stages"]["embed_images"] = f"ok — {image_count} images"
        else:
            result["stages"]["embed_images"] = "skipped — no images"

        # ── Stage 5: Embed Sparse ───────────────────────────
        logger.info(f"[5/6] Building sparse vectors")
        chunked = await _stage_embed_sparse(chunked)
        result["stages"]["embed_sparse"] = "ok"

        # ── Stage 6: Index ──────────────────────────────────
        logger.info(f"[6/6] Indexing into Qdrant")
        index_result = await _stage_index(
            chunks=chunked,
            file_metadata=file_metadata
        )
        result["stages"]["index"] = (
            f"ok — {index_result['indexed']} indexed, "
            f"{index_result['failed']} failed"
        )

        # ── Optional: LLM Enrichment ────────────────────────
        if enrich_with_llm:
            logger.info("Enriching with LLM metadata")
            await _stage_llm_enrich(
                chunks=chunked,
                file_metadata=file_metadata
            )
            result["stages"]["llm_enrich"] = "ok"

        # ── Cleanup ─────────────────────────────────────────
        await _cleanup_vram()

        # ── Summary ─────────────────────────────────────────
        result["success"]       = True
        result["file_metadata"] = file_metadata
        result["chunk_count"]   = len(chunked)
        result["indexed"]       = index_result["indexed"]
        result["failed"]        = index_result["failed"]

        logger.info(
            f"Ingestion complete: {path.name} — "
            f"{len(chunked)} chunks, "
            f"{index_result['indexed']} indexed"
        )

        return result

    except Exception as e:
        logger.error(f"Ingestion failed for {path.name}: {e}")
        result["error"] = str(e)
        result["success"] = False
        return result


# ============================================================
# STAGE 1 — PARSE
# ============================================================
async def _stage_parse(file_path: Path) -> dict:
    """
    Routes file to correct parser.
    Returns raw chunks + file metadata.
    """
    try:
        from ingestion.router import route_file

        result = await route_file(file_path)

        if not result["success"]:
            return result

        logger.info(
            f"Parse complete — "
            f"type: {result['file_type']}, "
            f"chunks: {result['chunk_count']}"
        )
        return result

    except Exception as e:
        logger.error(f"Parse stage failed: {e}")
        return {"success": False, "error": str(e)}


# ============================================================
# STAGE 2 — CHUNK
# ============================================================
async def _stage_chunk(raw_chunks: list[dict]) -> list[dict]:
    """
    Applies hierarchical + semantic chunking.
    Builds parent/child tree + splits oversized chunks.
    """
    try:
        from chunking.semantic_chunker import run_chunking_pipeline

        chunked = await asyncio.to_thread(
            run_chunking_pipeline,
            raw_chunks
        )

        logger.info(
            f"Chunk complete — "
            f"input: {len(raw_chunks)}, "
            f"output: {len(chunked)}"
        )
        return chunked

    except Exception as e:
        logger.error(f"Chunk stage failed: {e}")
        return raw_chunks   # return raw if chunking fails


# ============================================================
# STAGE 3 — EMBED TEXT
# ============================================================
async def _stage_embed_text(chunks: list[dict]) -> list[dict]:
    """
    Embeds all text chunks with bge-m3.
    Skips pure image chunks.
    """
    try:
        from embedding.text_embedder import embed_chunks

        embedded = await embed_chunks(chunks)

        text_count = sum(
            1 for c in embedded
            if c.get("dense_vector")
        )
        logger.info(f"Text embed complete — {text_count} vectors generated")
        return embedded

    except Exception as e:
        logger.error(f"Text embed stage failed: {e}")
        return chunks


# ============================================================
# STAGE 4 — EMBED IMAGES
# ============================================================
async def _stage_embed_images(chunks: list[dict]) -> list[dict]:
    """
    Embeds image chunks with ColPali.
    Only runs if image chunks exist.
    """
    try:
        from embedding.image_embedder import (
            embed_image_chunks,
            unload_colpali
        )

        embedded = await embed_image_chunks(chunks)

        image_count = sum(
            1 for c in embedded
            if c.get("image_vectors")
        )
        logger.info(
            f"Image embed complete — "
            f"{image_count} ColPali vectors generated"
        )

        # Unload ColPali after use — free VRAM for LLM
        await asyncio.to_thread(unload_colpali)

        return embedded

    except Exception as e:
        logger.error(f"Image embed stage failed: {e}")
        return chunks


# ============================================================
# STAGE 5 — EMBED SPARSE
# ============================================================
async def _stage_embed_sparse(chunks: list[dict]) -> list[dict]:
    """
    Generates BM25 sparse vectors for all chunks.
    Builds index from corpus first.
    Saves index to disk.
    """
    try:
        from embedding.sparse_embedder import (
            build_bm25_index,
            embed_chunks_sparse,
            save_bm25_index
        )

        # Build BM25 index from all chunks
        await asyncio.to_thread(build_bm25_index, chunks)

        # Generate sparse vectors
        embedded = await asyncio.to_thread(
            embed_chunks_sparse, chunks
        )

        # Save index to disk
        await asyncio.to_thread(save_bm25_index)

        sparse_count = sum(
            1 for c in embedded
            if c.get("sparse_vector")
        )
        logger.info(
            f"Sparse embed complete — "
            f"{sparse_count} sparse vectors generated"
        )
        return embedded

    except Exception as e:
        logger.error(f"Sparse embed stage failed: {e}")
        return chunks


# ============================================================
# STAGE 6 — INDEX
# ============================================================
async def _stage_index(
    chunks: list[dict],
    file_metadata: dict
) -> dict:
    """
    Stores all chunks + vectors into Qdrant.
    Also indexes page summaries.
    """
    try:
        from vectordb.indexer import index_chunks, index_page_summaries

        # Index chunks
        index_result = await index_chunks(chunks)

        # Index page summaries
        await index_page_summaries(
            file_metadata=file_metadata,
            chunks=chunks
        )

        logger.info(
            f"Index complete — "
            f"indexed: {index_result['indexed']}, "
            f"failed: {index_result['failed']}"
        )
        return index_result

    except Exception as e:
        logger.error(f"Index stage failed: {e}")
        return {"indexed": 0, "failed": len(chunks)}


# ============================================================
# OPTIONAL — LLM ENRICHMENT
# ============================================================
async def _stage_llm_enrich(
    chunks: list[dict],
    file_metadata: dict
) -> None:
    """
    Optional LLM enrichment using Gemini.
    Extracts document metadata + generates summaries.
    Runs only when enrich_with_llm=True.
    """
    try:
        from llm.api_llm import (
            extract_document_metadata,
            summarize_document
        )

        # Get all text content for enrichment
        text_content = "\n".join([
            c.get("content", "")
            for c in chunks
            if c.get("chunk_type") in ("text", "heading")
        ])[:20000]  # limit to 20K chars

        if not text_content:
            return

        # Extract metadata
        doc_metadata = await extract_document_metadata(
            content=text_content,
            file_name=file_metadata.get("file_name", "")
        )

        if doc_metadata:
            file_metadata.update(doc_metadata)
            logger.info(f"LLM metadata extracted: {doc_metadata.keys()}")

        # Generate document summary
        summary = await summarize_document(
            content=text_content,
            file_name=file_metadata.get("file_name"),
            max_length=300
        )

        if summary:
            file_metadata["llm_summary"] = summary
            logger.info("LLM summary generated")

    except Exception as e:
        logger.warning(f"LLM enrichment failed: {e}")


# ============================================================
# BATCH INGESTION — multiple files
# ============================================================
async def ingest_batch(
    file_paths: list[str | Path],
    user_id: str = "system",
    max_concurrent: int = 2
) -> list[dict]:
    """
    Ingests multiple files concurrently.
    max_concurrent=2 — safe for 4GB VRAM.
    Returns list of ingestion results.
    """
    logger.info(
        f"Batch ingestion — "
        f"{len(file_paths)} files, "
        f"max concurrent: {max_concurrent}"
    )

    semaphore = asyncio.Semaphore(max_concurrent)

    async def ingest_one(file_path):
        async with semaphore:
            return await ingest_file(
                file_path=file_path,
                user_id=user_id
            )

    results = await asyncio.gather(
        *[ingest_one(fp) for fp in file_paths],
        return_exceptions=True
    )

    # Handle exceptions
    final_results = []
    for i, result in enumerate(results):
        if isinstance(result, Exception):
            logger.error(
                f"Batch ingestion failed for "
                f"{file_paths[i]}: {result}"
            )
            final_results.append({
                "file_name": Path(file_paths[i]).name,
                "success":   False,
                "error":     str(result)
            })
        else:
            final_results.append(result)

    success_count = sum(1 for r in final_results if r.get("success"))
    logger.info(
        f"Batch complete — "
        f"{success_count}/{len(file_paths)} succeeded"
    )

    return final_results


# ============================================================
# DELETE DOCUMENT
# ============================================================
async def delete_document(file_hash: str) -> dict:
    """
    Removes document from Qdrant.
    Deletes all chunks + page summaries.
    """
    try:
        from vectordb.indexer import delete_document as _delete

        result = await _delete(file_hash)
        logger.info(f"Document deleted: {file_hash}")
        return result

    except Exception as e:
        logger.error(f"Document deletion failed: {e}")
        return {"success": False, "error": str(e)}


# ============================================================
# VRAM CLEANUP
# ============================================================
async def _cleanup_vram() -> None:
    """
    Cleans up VRAM after ingestion.
    Unloads embedding models to free space for LLM.
    """
    try:
        import torch
        import gc

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            free_vram = torch.cuda.mem_get_info()[0] / (1024 ** 3)
            logger.info(f"VRAM cleanup done — free: {free_vram:.2f} GB")

    except Exception as e:
        logger.warning(f"VRAM cleanup failed: {e}")


# ============================================================
# GET INGESTION STATUS
# ============================================================
async def get_system_status() -> dict:
    """
    Returns full system status.
    Used by health check endpoint.
    """
    try:
        from vectordb.client import get_collection_info
        from llm.local_llm import check_ollama_health
        from llm.vision_llm import check_vision_health
        from llm.api_llm import check_gemini_health

        # Run all health checks in parallel
        (
            collection_info,
            ollama_health,
            vision_health,
            gemini_health
        ) = await asyncio.gather(
            asyncio.to_thread(get_collection_info),
            check_ollama_health(),
            check_vision_health(),
            check_gemini_health(),
            return_exceptions=True
        )

        return {
            "status":      "ok",
            "qdrant":      collection_info,
            "ollama":      ollama_health,
            "vision":      vision_health,
            "gemini":      gemini_health,
            "llm_mode":    settings.llm_mode,
        }

    except Exception as e:
        logger.error(f"Status check failed: {e}")
        return {"status": "error", "error": str(e)}