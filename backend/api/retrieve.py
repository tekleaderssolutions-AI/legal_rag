"""
api/retrieve.py — POST /retrieve : Retrieval only (no LLM), returns ranked chunks
"""
import logging

from fastapi import APIRouter, HTTPException

from backend.models import RetrieveRequest, RetrieveResponse
from backend.retrieval.hybrid_retriever import hybrid_retriever

log = logging.getLogger(__name__)
router = APIRouter()


@router.post("/retrieve", response_model=RetrieveResponse, summary="Hybrid Legal Retrieval")
async def retrieve(request: RetrieveRequest) -> RetrieveResponse:
    """
    Retrieve legal chunks without LLM generation.
    Supports: hybrid (default), bm25, or faiss only.
    """
    log.info(f"Retrieve query: '{request.query[:80]}' method={request.method}")

    try:
        chunks, metadata = hybrid_retriever.retrieve(
            query=request.query,
            top_k=request.top_k,
            method=request.method,  # type: ignore[arg-type]
        )
    except Exception as e:
        log.error(f"Retrieval error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

    return RetrieveResponse(
        query=request.query,
        chunks=chunks,
        total_retrieved=len(chunks),
        method=metadata.method,
    )
