"""
api/query.py — POST /query : Full RAG pipeline (retrieve + generate)
"""
import logging

from fastapi import APIRouter, HTTPException

from backend.models import QueryRequest, QueryResponse
from backend.retrieval.hybrid_retriever import hybrid_retriever
from backend.llm.openai_client import generate_legal_answer

log = logging.getLogger(__name__)
router = APIRouter()


@router.post("/query", response_model=QueryResponse, summary="Full Legal RAG Query")
async def query(request: QueryRequest) -> QueryResponse:
    """
    Full RAG pipeline:
    1. Hybrid retrieval (BM25 + FAISS + RRF)
    2. OpenAI answer generation from retrieved context
    3. Structured response with citations
    """
    log.info(f"RAG query: '{request.query[:80]}'")

    # 1. Retrieve
    try:
        chunks, metadata = hybrid_retriever.retrieve(
            query=request.query,
            top_k=request.top_k,
            method="hybrid",
        )
    except Exception as e:
        log.error(f"Retrieval error: {e}")
        raise HTTPException(status_code=500, detail=f"Retrieval failed: {str(e)}")

    # 2. Generate
    try:
        llm_response = await generate_legal_answer(request.query, chunks)
    except Exception as e:
        log.error(f"LLM generation error: {e}")
        raise HTTPException(status_code=502, detail=f"LLM generation failed: {str(e)}")

    top_chunk = chunks[0] if chunks else None
    answer = llm_response.get("answer", "")
    section = llm_response.get("section", "")
    body = llm_response.get("body", "")
    reference = llm_response.get("reference", "")

    if top_chunk is not None:
        if not section:
            section = f"Section {top_chunk.section_number}"
        if not body:
            body = top_chunk.text
        if not reference:
            reference = f"{top_chunk.act_title} ({top_chunk.act_id})"

    return QueryResponse(
        answer=answer,
        section=section,
        body=body,
        reference=reference,
    )
