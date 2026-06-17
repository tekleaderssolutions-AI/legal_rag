"""
hybrid_retriever.py — Combines BM25 + FAISS using layered semantic and heading-aware fusion.

Retrieval architecture:
    - BM25 remains the primary signal for legal text match.
    - Heading-only semantic retrieval provides a second semantic layer for legal section intent.
    - Full-section FAISS retrieval supplies broader semantic context.
    - Hybrid fusion uses weighted RRF plus reranking for final ranking.
"""
import logging
import re
from dataclasses import dataclass
from typing import Literal

from backend.config import settings
from backend.database import get_chunks_by_ids
from backend.models import LegalChunk, RetrievalMetadata
from backend.retrieval.bm25_retriever import BM25Result, bm25_retriever
from backend.retrieval.faiss_retriever import FAISSResult, faiss_retriever
from backend.retrieval.query_parser import query_parser
from backend.retrieval.reranker import reranker

log = logging.getLogger(__name__)

RetrievalMethod = Literal["hybrid", "bm25", "faiss"]


@dataclass
class RankedChunk:
    chunk_id: str
    rrf_score: float
    bm25_score: float = 0.0
    bm25_rank: int | None = None
    faiss_score: float = 0.0
    faiss_rank: int | None = None
    heading_score: float = 0.0
    heading_rank: int | None = None


class HybridRetriever:
    """
    Orchestrates BM25 + FAISS retrieval with explicit heading semantic support.
    """

    def __init__(
        self,
        rrf_k: int | None = None,
    ) -> None:
        self.rrf_k = rrf_k or settings.rrf_k

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        bm25_k: int | None = None,
        faiss_k: int | None = None,
        method: RetrievalMethod = "bm25",
    ) -> tuple[list[LegalChunk], RetrievalMetadata]:
        """
        Retrieve legal sections using a BM25-first, heading-aware hybrid pipeline.
        """
        top_k = top_k or settings.final_top_k
        bm25_k = bm25_k or settings.bm25_top_k
        faiss_k = faiss_k or settings.faiss_top_k

        bm25_results: list[BM25Result] = []
        faiss_results: list[FAISSResult] = []
        heading_results: list[FAISSResult] = []

        parsed = query_parser.parse(query)
        query_act = parsed.get("act_name")
        query_section = parsed.get("section_number")
        intent = parsed.get("intent")
        normalized_query = parsed.get("normalized_query", query.lower())

        log.info(f"Query parsed: act={query_act}, section={query_section}, intent={intent}")

        if method in ("hybrid", "bm25"):
            bm25_results = bm25_retriever.retrieve(
                query,
                top_k=bm25_k,
                query_section=query_section,
                query_act=query_act,
                query_intent=intent,
            )
            log.debug(f"BM25 returned {len(bm25_results)} results")

        if method == "hybrid":
            heading_results = faiss_retriever.retrieve_headings(query, top_k=faiss_k)
            log.debug(f"Heading FAISS returned {len(heading_results)} results")

        if method in ("hybrid", "faiss"):
            faiss_results = faiss_retriever.retrieve(query, top_k=faiss_k)
            log.debug(f"FAISS returned {len(faiss_results)} results")

        if method == "hybrid":
            ranked = self._rrf_fuse_three_way(bm25_results, faiss_results, heading_results)
        elif method == "bm25":
            ranked = [
                RankedChunk(
                    chunk_id=r.chunk_id,
                    rrf_score=r.score,
                    bm25_score=r.score,
                    bm25_rank=r.rank,
                )
                for r in bm25_results
            ]
        else:  # faiss
            ranked = [
                RankedChunk(
                    chunk_id=r.chunk_id,
                    rrf_score=r.score,
                    faiss_score=r.score,
                    faiss_rank=r.rank,
                )
                for r in faiss_results
            ]

        top_candidates = ranked[:max(20, top_k)]
        chunk_ids = [r.chunk_id for r in top_candidates]

        if not chunk_ids:
            return [], RetrievalMetadata(
                bm25_count=0,
                faiss_count=0,
                rrf_top_k=top_k,
                method=method,
            )

        db_rows = get_chunks_by_ids(chunk_ids)
        db_map = {row["chunk_id"]: row for row in db_rows}

        candidate_chunks: list[LegalChunk] = []
        for ranked_item in top_candidates:
            row = db_map.get(ranked_item.chunk_id)
            if not row:
                continue

            chunk = LegalChunk(
                chunk_id=row["chunk_id"],
                act_title=row.get("act_title", ""),
                act_id=row.get("act_id", ""),
                enactment_date=row.get("enactment_date", ""),
                chapter_id=row.get("chapter_id", ""),
                chapter_name=row.get("chapter_name", ""),
                section_number=row.get("section_number", ""),
                section_heading=row.get("section_heading", ""),
                text=row.get("text", ""),
                search_text=row.get("search_text", ""),
                body_text=row.get("body_text", ""),
                legal_domain=row.get("legal_domain", "general"),
                is_primary_source=row.get("is_primary_source", False),
                score=ranked_item.rrf_score,
                bm25_score=ranked_item.bm25_score,
                faiss_score=ranked_item.faiss_score,
                retrieval_method=method,
            )
            candidate_chunks.append(chunk)

        if not candidate_chunks:
            return [], RetrievalMetadata(
                bm25_count=len(bm25_results),
                faiss_count=len(faiss_results),
                rrf_top_k=top_k,
                method=method,
            )

        bm25_norm = self._normalize_scores([c.bm25_score for c in candidate_chunks])
        faiss_norm = self._normalize_scores([c.faiss_score for c in candidate_chunks])

        heading_texts = [chunk.section_heading or chunk.section_number or chunk.act_title for chunk in candidate_chunks]
        if faiss_retriever.is_ready:
            heading_semantic_scores = faiss_retriever.semantic_similarity(query, heading_texts)
        else:
            heading_semantic_scores = [bm25_retriever._heading_similarity(query, chunk.section_heading) for chunk in candidate_chunks]

        heading_norm = self._normalize_scores(heading_semantic_scores)

        for chunk, bm25_val, faiss_val, heading_val in zip(candidate_chunks, bm25_norm, faiss_norm, heading_norm):
            chunk.bm25_score = bm25_val
            chunk.faiss_score = faiss_val

            base_score = (
                0.62 * bm25_val +
                0.16 * faiss_val +
                0.12 * heading_val
            )

            if intent in {"definition", "punishment", "liability", "rights", "procedure", "purpose"}:
                base_score += 0.10 * heading_val

            if self._is_preamble_or_illustration(chunk.section_heading) and not self._query_requests_preamble(normalized_query, intent):
                base_score *= 0.80
                log.debug(f"Applied preamble/illustration penalty to {chunk.chunk_id}")

            chunk.score = max(0.0, min(100.0, base_score))

        if reranker.is_ready:
            rerank_texts = [chunk.search_text or chunk.text or chunk.body_text for chunk in candidate_chunks]
            rerank_scores = reranker.rerank(query, rerank_texts)
            rerank_norm = self._normalize_scores([float(score) for score in rerank_scores])
            for chunk, rerank_val in zip(candidate_chunks, rerank_norm):
                chunk.rerank_score = rerank_val
                chunk.score = 0.78 * chunk.score + 0.10 * chunk.faiss_score + 0.12 * rerank_val

        final_norm = self._normalize_scores([chunk.score for chunk in candidate_chunks])
        for chunk, confidence in zip(candidate_chunks, final_norm):
            chunk.confidence_score = confidence
            chunk.score = confidence

        seen_sections = set()
        final_chunks: list[LegalChunk] = []
        for chunk in candidate_chunks:
            section_key = (chunk.act_title, chunk.section_number)
            if section_key not in seen_sections:
                seen_sections.add(section_key)
                final_chunks.append(chunk)

        final_chunks.sort(key=lambda c: c.score, reverse=True)
        final_chunks = final_chunks[:top_k]

        metadata = RetrievalMetadata(
            bm25_count=len(bm25_results),
            faiss_count=len(faiss_results),
            rrf_top_k=top_k,
            method=method,
        )

        return final_chunks, metadata

    def _normalize_scores(self, values: list[float]) -> list[float]:
        if not values:
            return []

        min_val = min(values)
        max_val = max(values)
        if max_val <= min_val:
            return [100.0 if v > 0 else 0.0 for v in values]

        return [max(0.0, min(100.0, (v - min_val) / (max_val - min_val) * 100.0)) for v in values]

    def _is_preamble_or_illustration(self, heading: str) -> bool:
        if not heading:
            return False
        normalized = heading.lower()
        return bool(re.search(r"\b(preamble|objective|purpose|background|illustration|example|explanation|note|proviso|schedule)\b", normalized))

    def _query_requests_preamble(self, normalized_query: str, intent: str | None) -> bool:
        if intent == "purpose":
            return True
        return bool(re.search(r"\b(preamble|purpose|objective|aim|aims|background|why|purpose of)\b", normalized_query))

    def _rrf_fuse_three_way(
        self,
        bm25_results: list[BM25Result],
        faiss_results: list[FAISSResult],
        heading_results: list[FAISSResult],
    ) -> list[RankedChunk]:
        scores: dict[str, RankedChunk] = {}

        for r in bm25_results:
            rrf = 1.0 / (self.rrf_k + r.rank)
            weighted_rrf = rrf * 0.65
            if r.chunk_id not in scores:
                scores[r.chunk_id] = RankedChunk(chunk_id=r.chunk_id, rrf_score=0.0)
            scores[r.chunk_id].rrf_score += weighted_rrf
            scores[r.chunk_id].bm25_score = r.score
            scores[r.chunk_id].bm25_rank = r.rank

        for r in faiss_results:
            rrf = 1.0 / (self.rrf_k + r.rank)
            weighted_rrf = rrf * 0.20
            if r.chunk_id not in scores:
                scores[r.chunk_id] = RankedChunk(chunk_id=r.chunk_id, rrf_score=0.0)
            scores[r.chunk_id].rrf_score += weighted_rrf
            scores[r.chunk_id].faiss_score = r.score
            scores[r.chunk_id].faiss_rank = r.rank

        for r in heading_results:
            rrf = 1.0 / (self.rrf_k + r.rank)
            weighted_rrf = rrf * 0.15
            if r.chunk_id not in scores:
                scores[r.chunk_id] = RankedChunk(chunk_id=r.chunk_id, rrf_score=0.0)
            scores[r.chunk_id].rrf_score += weighted_rrf
            scores[r.chunk_id].heading_score = r.score
            scores[r.chunk_id].heading_rank = r.rank

        return sorted(scores.values(), key=lambda x: x.rrf_score, reverse=True)


# Module-level singleton
hybrid_retriever = HybridRetriever()
