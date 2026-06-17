"""
main.py — FastAPI application entry point for the Indian Legal RAG system.

Startup sequence:
  1. Init PostgreSQL connection pool
  2. Load BM25 index from PostgreSQL (all chunk texts)
  3. Load FAISS index from disk
  4. Mount API routers
"""
import logging
import sys
import time
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.config import settings
from backend.database import close_pool, get_all_texts_for_bm25, init_pool, ping
from backend.models import HealthResponse
from backend.retrieval.bm25_retriever import bm25_retriever
from backend.retrieval.faiss_retriever import faiss_retriever
from backend.api import query as query_router
from backend.api import retrieve as retrieve_router
from backend.api import evaluate as evaluate_router
from backend.retrieval.query_parser import query_parser
from backend.retrieval.reranker import reranker

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("backend.log", encoding="utf-8"),
    ],
)
log = logging.getLogger(__name__)


# ── Lifespan ───────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown lifecycle."""
    t0 = time.time()
    log.info("=" * 60)
    log.info("Indian Legal RAG System — Starting up")
    log.info("=" * 60)

    # 1. PostgreSQL
    log.info("[1/3] Initializing PostgreSQL connection pool...")
    init_pool(minconn=2, maxconn=10)
    if not ping():
        log.error("Cannot connect to PostgreSQL — aborting startup")
        sys.exit(1)
    log.info("PostgreSQL connected.")

    # 2. BM25
    log.info("[2/3] Building BM25 index from PostgreSQL...")
    rows = get_all_texts_for_bm25()
    bm25_retriever.build_index(rows)
    log.info(f"BM25 ready. {bm25_retriever.doc_count:,} documents.")

    # 3. FAISS
    log.info("[3/3] Loading FAISS index and embedding model...")
    faiss_retriever.load()
    log.info(f"FAISS ready. {faiss_retriever.total_vectors:,} vectors.")

    # 4. Query Parser
    log.info("[4/5] Loading Query Parser...")
    query_parser.load_acts()

    # 5. Reranker
    log.info("[5/5] Loading CrossEncoder Reranker...")
    reranker.load()

    elapsed = time.time() - t0
    log.info(f"Startup complete in {elapsed:.1f}s")
    log.info("=" * 60)

    yield  # Application runs here

    # Shutdown
    log.info("Shutting down...")
    close_pool()
    log.info("Goodbye.")


# ── App ────────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Indian Legal RAG API",
    description=(
        "Production-grade Hybrid Retrieval Augmented Generation system "
        "for 858 Indian Acts. Uses BM25 + FAISS + RRF + OpenAI GPT."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS — allow Next.js frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:3001"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Routers ────────────────────────────────────────────────────────────────────
app.include_router(query_router.router, tags=["RAG"])
app.include_router(retrieve_router.router, tags=["Retrieval"])
app.include_router(evaluate_router.router, tags=["Evaluation"])


# ── Health ─────────────────────────────────────────────────────────────────────
@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health() -> HealthResponse:
    db_ok = ping()
    return HealthResponse(
        status="ok" if (bm25_retriever.is_ready and faiss_retriever.is_ready and db_ok) else "degraded",
        bm25_indexed=bm25_retriever.is_ready,
        faiss_loaded=faiss_retriever.is_ready,
        db_connected=db_ok,
        total_chunks=bm25_retriever.doc_count,
    )


# ── Error handlers ─────────────────────────────────────────────────────────────
@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    log.error(f"Unhandled error: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error", "error": str(exc)},
    )


# ── Run ────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run(
        "backend.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=False,
        log_level=settings.log_level.lower(),
    )
