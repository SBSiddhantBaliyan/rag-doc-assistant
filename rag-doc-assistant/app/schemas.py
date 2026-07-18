from typing import Optional

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    max_retries: Optional[int] = Field(None, ge=0, le=5)


class SourceOut(BaseModel):
    source: str
    chunk_id: str
    reason: str = ""


class QueryResponse(BaseModel):
    question: str
    rewritten_query: str
    query_type: str
    answer: str
    sources: list[SourceOut]
    retries_used: int
    route: str


class IngestUrlsRequest(BaseModel):
    urls: list[str] = Field(..., min_length=1, max_length=20)


class IngestResponse(BaseModel):
    documents_loaded: int
    chunks_indexed: int


class DocumentsResponse(BaseModel):
    documents: list[dict]
    total_chunks: int


class FeedbackRequest(BaseModel):
    question: str
    rating: str = Field(..., pattern="^(up|down)$")
    comment: Optional[str] = Field(None, max_length=1000)


class FeedbackResponse(BaseModel):
    status: str
    feedback_id: str
