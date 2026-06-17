"""
bm25_retriever.py — BM25 keyword retrieval with field weighting and exact-match boosting.

Field weights:
- act_title: x12 (highest priority for exact act name matches)
- section_number: x8 (high priority for direct section lookups)
- section_heading: x14 (key legal terminology)
- search_text: x2 (enriched metadata)
- body_text: x1 (content)

Exact match boosting:
- If query section == document section: +1000 (dominates ranking)
- If query act == document act: +500 (strong boost)
- If is_primary_source: +100 (definitions/penalties prioritized)
"""
import logging
import re
from dataclasses import dataclass, field

from rank_bm25 import BM25Okapi

log = logging.getLogger(__name__)

STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "in", "to", "for",
    "is", "it", "be", "as", "at", "by", "we", "on", "that", "this",
    "with", "are", "from", "has", "have", "shall", "may", "not",
    "such", "any", "all", "been", "but", "if", "no", "was",
}


@dataclass
class BM25Result:
    chunk_id: str
    score: float
    rank: int
    raw_score: float = 0.0  # BM25 score before boosting
    boost_applied: float = 0.0  # Exact match boost applied


class BM25Retriever:
    """
    BM25Okapi index with legal-aware field weighting and exact-match boosting.
    PRIMARY retrieval engine for legal queries.
    """

    def __init__(self) -> None:
        self._index: BM25Okapi | None = None
        self._chunk_ids: list[str] = []
        self._chunk_metadata: list[dict] = []  # Store metadata for boosting
        self._is_ready: bool = False

    # ── Build ──────────────────────────────────────────────────────────────────

    def build_index(self, rows: list[dict]) -> None:
        """
        Build BM25 index from structured chunk fields with weighted field combination.
        
        Weighting strategy:
        - act_title: x10 (exact act name is highest priority)
        - section_number: x5 (section lookups are common)
        - section_heading: x5 (legal terminology)
        - search_text: x2 (enriched metadata)
        - body_text: x1 (content weight)
        """
        log.info(f"Building legal-aware BM25 index from {len(rows):,} chunks...")
        corpus_ids: list[str] = []
        tokenized_corpus: list[list[str]] = []
        chunk_meta: list[dict] = []

        for row in rows:
            cid = row.get("chunk_id", "")
            
            # Extract fields
            act_title = row.get("act_title", "") or ""
            section_heading = row.get("section_heading", "") or ""
            section_number = row.get("section_number", "") or ""
            search_text = row.get("search_text", "") or row.get("text", "") or ""
            body_text = row.get("body_text", "") or ""
            is_primary = row.get("is_primary_source", False)
            legal_domain = row.get("legal_domain", "general")

            # Tokenize each field
            tokens_act = self._tokenize(act_title)
            tokens_section_num = self._tokenize(section_number)
            tokens_heading = self._tokenize(section_heading)
            tokens_search = self._tokenize(search_text)
            tokens_body = self._tokenize(body_text)

            # Apply field-weight replication
            # Higher weights = more importance in BM25 scoring
            weighted_tokens = (
                tokens_act * 12 +           # Act title: VERY HIGH priority
                tokens_section_num * 8 +    # Section number: HIGH priority
                tokens_heading * 14 +       # Heading: VERY HIGH priority (strong legal signal)
                tokens_search * 2 +         # Search text: MEDIUM priority
                tokens_body * 1             # Body: NORMAL priority
            )

            corpus_ids.append(cid)
            tokenized_corpus.append(weighted_tokens)
            
            # Store metadata for exact-match boosting during retrieval
            chunk_meta.append({
                "chunk_id": cid,
                "act_title": act_title,
                "section_number": section_number,
                "section_heading": section_heading,
                "is_primary_source": is_primary,
                "legal_domain": legal_domain
            })

        self._chunk_ids = corpus_ids
        self._chunk_metadata = chunk_meta
        self._index = BM25Okapi(tokenized_corpus)
        self._is_ready = True
        log.info(f"BM25 index ready. {len(self._chunk_ids):,} documents indexed with field weighting.")

    # ── Retrieve ───────────────────────────────────────────────────────────────

    def retrieve(self, query: str, top_k: int = 20, **query_context) -> list[BM25Result]:
        """
        Retrieve top_k chunks using BM25 + exact-match boosting.
        
        Args:
            query: Search query string
            top_k: Number of results to return
            **query_context: Optional context from query parser
                - query_section: Expected section number (for exact match boost)
                - query_act: Expected act name (for exact match boost)
        
        Returns:
            List of BM25Result sorted by boosted score (descending)
        """
        if not self._is_ready or self._index is None:
            log.warning("BM25 index not ready — returning empty results")
            return []

        query_tokens = self._tokenize(query)
        if not query_tokens:
            return []

        # Get raw BM25 scores
        raw_scores: list[float] = self._index.get_scores(query_tokens).tolist()

        # Extract query context for exact matching
        query_section = query_context.get("query_section", None)
        query_act = query_context.get("query_act", None)
        query_intent = query_context.get("query_intent", None)

        # Create results with exact-match boosting + heading relevance
        results_with_boost = []
        for idx, (chunk_id, raw_score) in enumerate(zip(self._chunk_ids, raw_scores)):
            # Apply exact-match boosts
            boost = 0.0
            
            # Get metadata for this chunk
            meta = self._chunk_metadata[idx] if idx < len(self._chunk_metadata) else {}
            section_number = meta.get("section_number", "")
            act_title = meta.get("act_title", "")
            section_heading = meta.get("section_heading", "")
            
            # Section number exact match
            section_match = query_section and section_number.upper() == query_section.upper()
            act_match = query_act and act_title.lower() == query_act.lower()

            if section_match and act_match:
                boost += 2200
                log.debug(f"Exact act+section boost applied to {chunk_id}")
            elif section_match:
                boost += 1200
                log.debug(f"Section match boost applied to {chunk_id}")
            elif act_match:
                boost += 800
                log.debug(f"Act match boost applied to {chunk_id}")

            # Heading similarity boost
            heading_score = self._heading_similarity(query, section_heading)
            if heading_score > 0:
                heading_boost = heading_score * 400
                boost += heading_boost
                log.debug(f"Heading similarity boost ({heading_score:.2f})={heading_boost:.1f} applied to {chunk_id}")

            # Intent-aware heading boosts
            heading_lower = section_heading.lower()
            if query_intent == "definition":
                if any(keyword in heading_lower for keyword in ["definition", "meaning", "interpretation", "defined", "meaning of"]):
                    boost += 250
                    log.debug(f"Definition intent boost applied to {chunk_id}")
                elif len(heading_lower.split()) <= 5:
                    boost += 120
                    log.debug(f"Short definition heading boost applied to {chunk_id}")
            elif query_intent == "punishment":
                if any(keyword in heading_lower for keyword in ["punishment", "penalty", "fine", "imprisonment", "sentence", "liable", "punishable"]):
                    boost += 220
                    log.debug(f"Punishment intent boost applied to {chunk_id}")
            elif query_intent == "liability":
                if any(keyword in heading_lower for keyword in ["liability", "liable", "responsible", "culpable"]):
                    boost += 180
                    log.debug(f"Liability intent boost applied to {chunk_id}")
            elif query_intent == "rights":
                if any(keyword in heading_lower for keyword in ["right", "entitled", "may", "shall have"]):
                    boost += 150
                    log.debug(f"Rights intent boost applied to {chunk_id}")
            elif query_intent == "procedure":
                if any(keyword in heading_lower for keyword in ["procedure", "process", "manner", "method", "filing"]):
                    boost += 140
                    log.debug(f"Procedure intent boost applied to {chunk_id}")

            # Primary source boost (definitions, penalties, etc.)
            if meta.get("is_primary_source", False):
                boost += 100

            # Preamble/illustration penalty unless the query explicitly asks for it
            if self._is_preamble_or_illustration(section_heading) and not self._query_requests_preamble(query, query_intent):
                boost -= 80
                log.debug(f"Preamble/illustration penalty applied to {chunk_id}")
            
            # Final boosted score
            boosted_score = raw_score + boost
            
            results_with_boost.append({
                "chunk_id": chunk_id,
                "raw_score": raw_score,
                "boost": boost,
                "boosted_score": boosted_score,
                "index": idx
            })

        # Sort by boosted score (descending)
        results_with_boost.sort(key=lambda x: x["boosted_score"], reverse=True)

        # Create final results
        results: list[BM25Result] = []
        for rank, result in enumerate(results_with_boost[:top_k], start=1):
            results.append(
                BM25Result(
                    chunk_id=result["chunk_id"],
                    score=result["boosted_score"],
                    rank=rank,
                    raw_score=result["raw_score"],
                    boost_applied=result["boost"]
                )
            )

        log.debug(f"BM25 retrieved {len(results)} results (top-k={top_k})")
        return results

    def _heading_similarity(self, query: str, heading: str) -> float:
        if not query or not heading:
            return 0.0

        query_normalized = query.lower().strip()
        heading_normalized = heading.lower().strip()
        query_tokens = set(self._tokenize(query_normalized))
        heading_tokens = set(self._tokenize(heading_normalized))
        if not query_tokens or not heading_tokens:
            return 0.0

        # Exact phrase / substring match is the strongest signal for concise legal headings.
        if heading_normalized == query_normalized:
            return 1.0
        if heading_normalized in query_normalized or query_normalized in heading_normalized:
            return 0.95

        common = query_tokens.intersection(heading_tokens)
        if not common:
            return 0.0

        union = query_tokens.union(heading_tokens)
        overlap_ratio = len(common) / len(union)
        recall_ratio = len(common) / len(query_tokens)
        heading_precision = len(common) / len(heading_tokens)

        # Prefer concise headings with strong token overlap.
        if len(heading_tokens) <= 5 and heading_precision >= 0.75:
            return max(0.8, overlap_ratio)

        return max(overlap_ratio, recall_ratio * 0.7, heading_precision * 0.7)

    def _is_preamble_or_illustration(self, heading: str) -> bool:
        if not heading:
            return False
        normalized = heading.lower()
        return any(
            token in normalized for token in [
                "preamble", "objective", "purpose", "background",
                "illustration", "example", "explanation", "note", "proviso",
                "schedule"
            ]
        )

    def _query_requests_preamble(self, query: str, intent: str | None) -> bool:
        if intent == "purpose":
            return True
        normalized = query.lower()
        return bool(re.search(r"\b(preamble|purpose|objective|aim|aims|background|why|purpose of)\b", normalized))

    # ── Helpers ────────────────────────────────────────────────────────────────

    def _tokenize(self, text: str) -> list[str]:
        """
        Tokenizes text: lowercase, split on non-alphanumeric, remove stopwords.
        """
        if not text:
            return []
        
        # Lowercase and split on non-alphanumeric (preserve numbers/letters)
        tokens = re.findall(r'\b[a-z0-9]+\b', text.lower())
        
        # Remove stopwords
        tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 1]
        
        return tokens

    @property
    def is_ready(self) -> bool:
        return self._is_ready

    @property
    def doc_count(self) -> int:
        return len(self._chunk_ids)


# Module-level singleton
bm25_retriever = BM25Retriever()
