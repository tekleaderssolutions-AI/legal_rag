"""
models.py — Pydantic request/response models for the Legal RAG API
"""
from typing import Any
from pydantic import BaseModel, Field


# ── Request Models ─────────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    query: str = Field(..., min_length=3, description="Legal question from the user")
    top_k: int = Field(5, ge=1, le=20, description="Number of chunks to retrieve")
    include_chunks: bool = Field(True, description="Include raw retrieved chunks in response")


class RetrieveRequest(BaseModel):
    query: str = Field(..., min_length=3)
    top_k: int = Field(10, ge=1, le=50)
    method: str = Field("bm25", pattern="^(hybrid|bm25|faiss)$")


class EvaluateRequest(BaseModel):
    queries: list[dict[str, Any]] | None = Field(
        None,
        description="Custom queries. If None, uses built-in benchmark.",
    )
    top_k: int = Field(5, ge=1, le=20)


# ── Chunk Models ───────────────────────────────────────────────────────────────

class LegalChunk(BaseModel):
    chunk_id: str
    act_title: str
    act_id: str
    section_number: str
    section_heading: str
    chapter_id: str = ""
    chapter_name: str = ""
    enactment_date: str = ""
    text: str
    search_text: str = ""          # Enriched text for retrieval
    body_text: str = ""            # Actual section body
    legal_domain: str = ""         # Category: criminal/civil/commercial/etc
    is_primary_source: bool = True # Definition/interpretation/penalty sections
    score: float = 0.0
    bm25_score: float = 0.0
    faiss_score: float = 0.0
    rerank_score: float = 0.0
    confidence_score: float = 0.0
    retrieval_method: str = "bm25"


class Source(BaseModel):
    act_title: str
    act_id: str
    section_number: str
    section_heading: str


# ── Response Models ────────────────────────────────────────────────────────────

class RetrievalMetadata(BaseModel):
    bm25_count: int
    faiss_count: int
    rrf_top_k: int
    method: str


class QueryResponse(BaseModel):
    answer: str
    section: str
    body: str
    reference: str


class RetrieveResponse(BaseModel):
    query: str
    chunks: list[LegalChunk]
    total_retrieved: int
    method: str


class EvalResult(BaseModel):
    query: str
    expected_act: str
    expected_section: str
    top_1: bool
    recall_at_5: bool
    recall_at_10: bool
    reciprocal_rank: float
    retrieved_sections: list[str]


class EvaluateResponse(BaseModel):
    top_1_accuracy: float
    recall_at_5: float
    recall_at_10: float
    mrr: float
    total_queries: int
    results: list[EvalResult]


class HealthResponse(BaseModel):
    status: str
    bm25_indexed: bool
    faiss_loaded: bool
    db_connected: bool
    total_chunks: int
