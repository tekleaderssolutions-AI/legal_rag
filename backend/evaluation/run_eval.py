import asyncio
import logging
import sys
import time

from backend.config import settings
from backend.database import init_pool, close_pool, get_all_texts_for_bm25
from backend.retrieval.bm25_retriever import bm25_retriever
from backend.retrieval.faiss_retriever import faiss_retriever
from backend.retrieval.query_parser import query_parser
from backend.retrieval.reranker import reranker
from backend.evaluation.evaluator import run_evaluation

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s — %(message)s")

def main():
    print("Initializing components...")
    init_pool(minconn=1, maxconn=5)
    
    # Load BM25
    rows = get_all_texts_for_bm25()
    bm25_retriever.build_index(rows)
    
    # Load FAISS
    faiss_retriever.load()
    
    # Load query parser
    query_parser.load_acts()
    
    # Load reranker
    reranker.load()
    
    print("\n--- Running Evaluation in HYBRID Mode ---")
    hybrid_res = run_evaluation(top_k=5)
    print(f"Hybrid Results: Top-1={hybrid_res.top_1_accuracy}, Recall@5={hybrid_res.recall_at_5}, Recall@10={hybrid_res.recall_at_10}, MRR={hybrid_res.mrr}")
    
    # We want to temporarily monkeypatch or run with method="bm25"
    # Let's modify evaluator.py to accept a method parameter or patch retrieve() call.
    # But first, let's run the hybrid evaluation.
    
    close_pool()

if __name__ == "__main__":
    main()
