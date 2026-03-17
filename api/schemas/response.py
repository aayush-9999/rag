from pydantic import BaseModel
from typing import Optional, List


class CitationResponse(BaseModel):
    citation_str: str
    file_name:    Optional[str]
    file_type:    Optional[str]
    page_number:  Optional[int]
    section_h1:   Optional[str]
    section_h2:   Optional[str]
    chunk_type:   Optional[str]
    rerank_score: Optional[float]


class QueryResponse(BaseModel):
    response:    str
    citations:   List[CitationResponse]
    intent:      str
    pipeline:    str
    session_id:  str


class UploadResponse(BaseModel):
    success:      bool
    file_name:    str
    chunk_count:  Optional[int]
    indexed:      Optional[int]
    file_type:    Optional[str]
    stages:       Optional[dict]
    error:        Optional[str]


class DocumentResponse(BaseModel):
    file_name:        Optional[str]
    file_type:        Optional[str]
    file_size_kb:     Optional[float]
    file_hash:        Optional[str]
    upload_timestamp: Optional[str]
    total_pages:      Optional[int]
    total_chunks:     Optional[int]
    has_tables:       Optional[bool]
    has_images:       Optional[bool]


class NewChatResponse(BaseModel):
    session_id:   str
    user_id:      str
    message:      str


class DeleteResponse(BaseModel):
    success:         bool
    file_hash:       str
    chunks_deleted:  Optional[int]
    error:           Optional[str]