"""
faiss_retriever.py — Semantic retrieval using FAISS + BGE-small embeddings.
Loads the pre-built index from disk at startup.
"""
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from backend.config import settings

log = logging.getLogger(__name__)


@dataclass
class FAISSResult:
    chunk_id: str
    score: float   # cosine similarity (inner product of normalized vectors)
    rank: int


class FAISSRetriever:
    """
    Wraps a pre-built FAISS IndexFlatIP for cosine-similarity search.
    Uses BAAI/bge-small-en-v1.5 to embed queries at runtime.
    """

    def __init__(self) -> None:
        self._index: faiss.Index | None = None
        self._heading_index: faiss.Index | None = None
        self._id_map: list[str] = []          # position → chunk_id
        self._model: SentenceTransformer | None = None
        self._is_ready: bool = False

    # ── Load ───────────────────────────────────────────────────────────────────

    def load(
        self,
        index_path: str | None = None,
        heading_index_path: str | None = None,
        metadata_path: str | None = None,
    ) -> None:
        try:
            index_path = index_path or settings.faiss_index_path
            heading_index_path = heading_index_path or settings.heading_faiss_index_path
            metadata_path = metadata_path or settings.chunk_metadata_path

            log.info(f"Loading FAISS index from: {index_path}")
            self._index = faiss.read_index(index_path)
            log.info(f"FAISS index loaded. ntotal={self._index.ntotal:,}")

            if Path(heading_index_path).exists():
                log.info(f"Loading heading FAISS index from: {heading_index_path}")
                self._heading_index = faiss.read_index(heading_index_path)
                log.info(f"Heading FAISS index loaded. ntotal={self._heading_index.ntotal:,}")
            else:
                log.warning(f"Heading FAISS index not found at {heading_index_path}; heading semantic retrieval disabled.")

            log.info(f"Loading chunk metadata from: {metadata_path}")
            with open(metadata_path, "r", encoding="utf-8") as fh:
                raw = json.load(fh)

            # metadata is a list of dicts ordered by vector id
            self._id_map = [entry["chunk_id"] for entry in raw]
            log.info(f"Chunk ID map ready. {len(self._id_map):,} entries.")

            log.info(f"Loading embedding model: {settings.embedding_model}")
            self._model = SentenceTransformer(settings.embedding_model)
            log.info("Embedding model loaded.")

            self._is_ready = True
        except BaseException as e:
            log.error(f"Failed to load FAISS retriever (running in degraded/BM25-only mode): {e}")
            self._is_ready = False

    # ── Retrieve ───────────────────────────────────────────────────────────────

    def retrieve(self, query: str, top_k: int = 20) -> list[FAISSResult]:
        """
        Embed query with BGE-small, search FAISS, return top_k results.
        """
        if not self._is_ready or self._index is None or self._model is None:
            log.warning("FAISS retriever not ready — returning empty results")
            return []

        # embed & normalize
        query_vec = self._model.encode(
            [query],
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype(np.float32)

        scores, indices = self._index.search(query_vec, top_k)
        scores = scores[0].tolist()
        indices = indices[0].tolist()

        results: list[FAISSResult] = []
        for rank, (idx, score) in enumerate(zip(indices, scores), start=1):
            if idx < 0 or idx >= len(self._id_map):
                continue
            results.append(
                FAISSResult(
                    chunk_id=self._id_map[idx],
                    score=float(score),
                    rank=rank,
                )
            )
        return results

    def retrieve_headings(self, query: str, top_k: int = 20) -> list[FAISSResult]:
        """Embed the query and search the heading-only FAISS index."""
        if not self._is_ready or self._heading_index is None or self._model is None:
            log.warning("Heading FAISS retriever not ready — returning empty results")
            return []

        query_vec = self._model.encode(
            [query],
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype(np.float32)

        scores, indices = self._heading_index.search(query_vec, top_k)
        scores = scores[0].tolist()
        indices = indices[0].tolist()

        results: list[FAISSResult] = []
        for rank, (idx, score) in enumerate(zip(indices, scores), start=1):
            if idx < 0 or idx >= len(self._id_map):
                continue
            results.append(
                FAISSResult(
                    chunk_id=self._id_map[idx],
                    score=float(score),
                    rank=rank,
                )
            )
        return results

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Utility: embed a list of texts (for evaluation)."""
        if self._model is None:
            raise RuntimeError("Model not loaded")
        return self._model.encode(
            texts,
            normalize_embeddings=True,
            batch_size=settings.embedding_batch_size,
            show_progress_bar=False,
        ).astype(np.float32)

    def semantic_similarity(self, query: str, texts: list[str]) -> list[float]:
        """Compute cosine similarity between the query and a list of candidate texts."""
        if self._model is None:
            log.warning("FAISS model not loaded — semantic similarity unavailable")
            return [0.0] * len(texts)

        query_vec = self._model.encode(
            [query],
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype(np.float32)
        text_vecs = self.embed_texts(texts)

        return [float(np.dot(query_vec[0], text_vecs[i])) for i in range(len(texts))]

    @property
    def is_ready(self) -> bool:
        return self._is_ready

    @property
    def total_vectors(self) -> int:
        return self._index.ntotal if self._index else 0


# Module-level singleton
faiss_retriever = FAISSRetriever()
