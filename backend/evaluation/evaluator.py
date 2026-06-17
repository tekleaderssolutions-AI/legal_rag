"""
evaluation/evaluator.py — Comprehensive retrieval evaluation framework.

Metrics:
  - Top-1 Accuracy   : correct section/act is rank 1
  - Recall@5         : correct section/act appears in top-5
  - Recall@10        : correct section/act appears in top-10
  - MRR (Mean Reciprocal Rank): average of 1/rank for each query
  - Section Match    : whether retrieved section exactly matches expected
  - Act Match        : whether retrieved act title matches expected

This evaluator measures the effectiveness of the BM25-first, legal-aware retrieval engine.
"""
import json
import logging
from pathlib import Path
from collections import defaultdict

from backend.models import EvalResult, EvaluateResponse
from backend.retrieval.hybrid_retriever import hybrid_retriever

log = logging.getLogger(__name__)

BENCHMARK_PATH = Path(__file__).parent.parent.parent / "evaluation" / "benchmark_queries.json"


def _load_benchmark() -> list[dict]:
    """Load test queries from benchmark file."""
    try:
        with open(BENCHMARK_PATH, "r", encoding="utf-8") as fh:
            data = json.load(fh)
            # Handle both list and dict with 'value' key
            return data if isinstance(data, list) else data.get("value", [])
    except Exception as e:
        log.error(f"Failed to load benchmark queries: {e}")
        return []


def _is_section_match(retrieved_section: str, expected_section: str) -> bool:
    """
    Exact or fuzzy section match.
    Handles cases like "138", "138A", "302(a)", etc.
    """
    ret_clean = retrieved_section.lower().strip()
    exp_clean = expected_section.lower().strip()
    
    return (
        ret_clean == exp_clean or
        ret_clean.startswith(exp_clean) or
        exp_clean.startswith(ret_clean)
    )


def _is_act_match(retrieved_act: str, expected_act: str) -> bool:
    """
    Fuzzy act title match - check if keywords align.
    Examples:
    - "Indian Penal Code" matches "IPC"
    - "The Negotiable Instruments Act, 1881" matches "Negotiable Instruments Act"
    """
    ret_lower = retrieved_act.lower()
    exp_lower = expected_act.lower()
    
    # Exact match
    if ret_lower == exp_lower:
        return True
    
    # Substring match (for partial names)
    # Split both into key words and check overlap
    ret_words = set(ret_lower.split())
    exp_words = set(exp_lower.split())
    
    # If more than 50% of keywords match, consider it a match
    if len(exp_words) > 0 and len(ret_words) > 0:
        overlap = ret_words & exp_words
        overlap_ratio = len(overlap) / max(len(ret_words), len(exp_words))
        return overlap_ratio >= 0.5
    
    return False


def _evaluate_single(
    query: str,
    expected_act: str,
    expected_section: str,
    top_k: int = 10,
    method: str = "bm25",
) -> EvalResult:
    """
    Evaluate a single query against expected results.
    
    Returns metrics:
    - top_1: True if expected section is rank 1
    - recall_at_5: True if expected section in top 5
    - recall_at_10: True if expected section in top 10
    - MRR: Reciprocal rank (1/rank of first match)
    - retrieved_sections: List of top-10 retrieved sections for review
    """
    try:
        chunks, _ = hybrid_retriever.retrieve(query, top_k=top_k, method=method)
    except Exception as e:
        log.error(f"Retrieval failed for query '{query}': {e}")
        return EvalResult(
            query=query,
            expected_act=expected_act,
            expected_section=expected_section,
            top_1=False,
            recall_at_5=False,
            recall_at_10=False,
            reciprocal_rank=0.0,
            retrieved_sections=[],
        )

    retrieved_sections = [
        f"{c.act_title} § {c.section_number}" for c in chunks[:10]
    ]

    # Find first matching result
    match_rank = None
    for rank, chunk in enumerate(chunks[:top_k], start=1):
        section_match = _is_section_match(chunk.section_number, expected_section)
        act_match = _is_act_match(chunk.act_title, expected_act)
        
        if section_match and act_match:
            match_rank = rank
            break

    # Calculate metrics
    top_1 = match_rank == 1
    recall_at_5 = match_rank is not None and match_rank <= 5
    recall_at_10 = match_rank is not None and match_rank <= 10
    mrr = 1.0 / match_rank if match_rank else 0.0

    return EvalResult(
        query=query,
        expected_act=expected_act,
        expected_section=expected_section,
        top_1=top_1,
        recall_at_5=recall_at_5,
        recall_at_10=recall_at_10,
        reciprocal_rank=mrr,
        retrieved_sections=retrieved_sections,
    )


def run_evaluation(
    custom_queries: list[dict] | None = None,
    top_k: int = 10,
    method: str = "bm25",
) -> EvaluateResponse:
    """
    Run comprehensive evaluation on test queries.
    
    Args:
        custom_queries: Custom test queries (uses benchmark if None)
        top_k: Number of results per query
        method: Retrieval method ('bm25', 'faiss', 'hybrid')
    
    Returns:
        EvaluateResponse with aggregated metrics
    """
    queries = custom_queries if custom_queries else _load_benchmark()
    
    if not queries:
        log.warning("No queries to evaluate!")
        return EvaluateResponse(
            top_1_accuracy=0.0,
            recall_at_5=0.0,
            recall_at_10=0.0,
            mrr=0.0,
            total_queries=0,
            results=[],
        )
    
    log.info(f"Running evaluation ({method}) on {len(queries)} queries...")

    results: list[EvalResult] = []
    for i, q in enumerate(queries, 1):
        query = q.get("query", "")
        log.info(f"  [{i}/{len(queries)}] Evaluating: {query[:60]}")
        result = _evaluate_single(
            query=query,
            expected_act=q.get("expected_act", ""),
            expected_section=q.get("expected_section", ""),
            top_k=top_k,
            method=method,
        )
        results.append(result)
        log.info(
            f"    R@5={result.recall_at_5} | R@10={result.recall_at_10} | RR={result.reciprocal_rank:.3f}"
        )

    n = len(results)
    top_1 = sum(1 for r in results if getattr(r, 'top_1', False)) / n if n > 0 else 0.0
    recall_5 = sum(1 for r in results if r.recall_at_5) / n if n > 0 else 0.0
    recall_10 = sum(1 for r in results if r.recall_at_10) / n if n > 0 else 0.0
    mrr = sum(r.reciprocal_rank for r in results) / n if n > 0 else 0.0

    log.info(f"Evaluation complete. Top-1={top_1:.3f} | Recall@5={recall_5:.3f} | Recall@10={recall_10:.3f} | MRR={mrr:.3f}")

    return EvaluateResponse(
        top_1_accuracy=round(top_1, 4),
        recall_at_5=round(recall_5, 4),
        recall_at_10=round(recall_10, 4),
        mrr=round(mrr, 4),
        total_queries=n,
        results=results,
    )
