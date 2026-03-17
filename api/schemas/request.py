from pydantic import BaseModel, Field
from typing import Optional


class QueryRequest(BaseModel):
    query:      str             = Field(..., min_length=1)
    session_id: str             = Field(...)
    user_id:    str             = Field(default="default_user")
    top_k:      Optional[int]   = Field(default=5)
    filters:    Optional[dict]  = Field(default=None)
    stream:     Optional[bool]  = Field(default=True)


class ChatRequest(BaseModel):
    message:    str             = Field(..., min_length=1)
    session_id: str             = Field(...)
    user_id:    str             = Field(default="default_user")
    stream:     Optional[bool]  = Field(default=True)


class NewChatRequest(BaseModel):
    user_id:    str             = Field(default="default_user")


class DeleteDocumentRequest(BaseModel):
    file_hash:  str             = Field(...)


class FilterRequest(BaseModel):
    file_name:   Optional[str]  = None
    file_type:   Optional[str]  = None
    chunk_type:  Optional[str]  = None
    page_number: Optional[int]  = None
    section_h1:  Optional[str]  = None