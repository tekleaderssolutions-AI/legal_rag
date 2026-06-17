"""
api/evaluate.py — POST /evaluate : Benchmark retrieval quality metrics
"""
import logging

from fastapi import APIRouter, HTTPException

from backend.models import EvaluateRequest, EvaluateResponse
from backend.evaluation.evaluator import run_evaluation

log = logging.getLogger(__name__)
router = APIRouter()


@router.post("/evaluate", response_model=EvaluateResponse, summary="Retrieval Evaluation")
async def evaluate(request: EvaluateRequest) -> EvaluateResponse:
    """
    Run retrieval evaluation using benchmark queries.
    Returns Recall@5, Recall@10, and MRR metrics.
    """
    log.info("Starting retrieval evaluation...")
    try:
        result = run_evaluation(
            custom_queries=request.queries,
            top_k=request.top_k,
        )
        return result
    except Exception as e:
        log.error(f"Evaluation error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
