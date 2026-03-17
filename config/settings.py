from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field
from functools import lru_cache
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):

    # --- LLM ---
    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    groq_api_key: str = Field(default="")
    llm_mode: str = Field(default="local")
    llm_local_model: str = Field(default="phi3.5")
    llm_api_model: str = Field(default="gemini-2.0-flash")
    llm_api_model: str = Field(default="llama-3.1-8b-instant")
    llm_vision_api_model: str = Field(default="gemini-2.0-flash")
    llm_vision_local_model: str = Field(default="moondream")

    # --- Ollama ---
    ollama_base_url: str = Field(default="http://localhost:11434")

    # --- Qdrant ---
    qdrant_host: str = Field(default="localhost")
    qdrant_port: int = Field(default=6333)
    qdrant_collection_chunks: str = Field(default="rag_chunks")
    qdrant_collection_pages: str = Field(default="rag_pages")

    # --- Embedding ---
    text_embedding_model: str = Field(default="BAAI/bge-m3")
    reranker_model: str = Field(default="BAAI/bge-reranker-v2-m3")
    colpali_model: str = Field(default="vidore/colpali-v1.2")

    # --- Retrieval ---
    retrieval_top_k_fetch: int = Field(default=20)
    retrieval_top_k_rerank: int = Field(default=10)
    retrieval_mode: str = Field(default="hybrid")

    # --- Chunking ---
    chunk_size: int = Field(default=512)
    chunk_overlap: int = Field(default=64)
    chunk_semantic_threshold: float = Field(default=0.5)

    # --- Memory ---
    mem0_history_limit: int = Field(default=5)

    # --- API ---
    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8000)
    api_reload: bool = Field(default=True)

    # --- Paths — computed from BASE_DIR, not from env ---
    @property
    def data_upload_dir(self) -> Path:
        return BASE_DIR / "data" / "uploads"

    @property
    def data_processed_dir(self) -> Path:
        return BASE_DIR / "data" / "processed"

    @property
    def data_index_dir(self) -> Path:
        return BASE_DIR / "data" / "indexes"

    @property
    def log_file(self) -> Path:
        return BASE_DIR / "logs" / "rag_system.log"

    # --- Logging ---
    log_level: str = Field(default="INFO")

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True
    )


@lru_cache()
def get_settings() -> Settings:
    return Settings()