from contextlib import asynccontextmanager
from fastapi import FastAPI
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fastapi.middleware.cors import CORSMiddleware
from utils.logger import get_logger
from config.settings import get_settings

logger = get_logger(__name__)
settings = get_settings()


# ============================================================
# LIFESPAN — startup + shutdown
# ============================================================
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Runs on startup and shutdown.
    Startup  — initialize connections + load indexes
    Shutdown — cleanup connections
    """
    # ── STARTUP ─────────────────────────────────────────────
    logger.info("Starting RAG System...")

    # Setup Qdrant collections
    try:
        from vectordb.client import setup_collections
        setup_collections()
        logger.info("Qdrant collections ready")
    except Exception as e:
        logger.error(f"Qdrant setup failed: {e}")

    # Load BM25 index from disk
    try:
        from embedding.sparse_embedder import load_bm25_index
        loaded = load_bm25_index()
        if loaded:
            logger.info("BM25 index loaded from disk")
        else:
            logger.warning(
                "BM25 index not found — "
                "will build on first ingestion"
            )
    except Exception as e:
        logger.warning(f"BM25 index load failed: {e}")

    # Create data directories
    try:
        settings.data_upload_dir.mkdir(parents=True, exist_ok=True)
        settings.data_processed_dir.mkdir(parents=True, exist_ok=True)
        settings.data_index_dir.mkdir(parents=True, exist_ok=True)
        settings.log_file.parent.mkdir(parents=True, exist_ok=True)
        logger.info("Data directories ready")
    except Exception as e:
        logger.error(f"Directory setup failed: {e}")

    logger.info("RAG System started successfully")

    yield   # app runs here

    # ── SHUTDOWN ────────────────────────────────────────────
    logger.info("Shutting down RAG System...")

    # Clean up VRAM
    try:
        import torch
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.info("VRAM cleaned up")
    except Exception:
        pass

    logger.info("RAG System shutdown complete")


# ============================================================
# APP INIT
# ============================================================
def create_app() -> FastAPI:
    """
    Creates and configures FastAPI application.
    """
    app = FastAPI(
        title="RAG System API",
        description=(
            "Multi-modal RAG system — "
            "PDF, DOCX, Images, CSV, Tables"
        ),
        version="1.0.0",
        lifespan=lifespan,
        docs_url="/docs",       # Swagger UI
        redoc_url="/redoc",     # ReDoc UI
    )

    # ── CORS ────────────────────────────────────────────────
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],        # tighten in production
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── ROUTES ──────────────────────────────────────────────
    _register_routes(app)

    return app


def _register_routes(app: FastAPI) -> None:
    """
    Registers all route modules.
    """
    from api.routes.upload    import router as upload_router
    from api.routes.query     import router as query_router
    from api.routes.chat      import router as chat_router
    from api.routes.documents import router as documents_router

    app.include_router(
        upload_router,
        prefix="/api",
        tags=["Upload"]
    )
    app.include_router(
        query_router,
        prefix="/api",
        tags=["Query"]
    )
    app.include_router(
        chat_router,
        prefix="/api",
        tags=["Chat"]
    )
    app.include_router(
        documents_router,
        prefix="/api",
        tags=["Documents"]
    )

    # Health check
    @app.get("/health", tags=["Health"])
    async def health():
        from orchestration.rag_pipeline import get_system_status
        return await get_system_status()

    # Root
    @app.get("/", tags=["Root"])
    async def root():
        return {
            "name":    "RAG System API",
            "version": "1.0.0",
            "docs":    "/docs",
            "status":  "running"
        }

    logger.info("All routes registered")


# ============================================================
# APP INSTANCE
# ============================================================
app = create_app()