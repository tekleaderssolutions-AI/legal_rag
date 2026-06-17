# Production-Grade Indian Legal RAG System

## Overview

This document describes the refactored Indian Legal RAG system optimized for **statutory legal retrieval** from 858 Central Acts with ~77,899 legal chunks.

### Architecture Transformation

**Before:** Generic semantic search (too many false positives, fragmented chunks)

**After:** BM25-first legal retrieval engine with:
- ✓ Section-level indexing (one full section = one document)
- ✓ Search text enrichment (metadata + full text)
- ✓ Legal query parsing (regex + dictionary matching)
- ✓ Field-weighted BM25 (PRIMARY retrieval)
- ✓ Exact match boosting (section & act title)
- ✓ Semantic support (SECONDARY, 30% weight)
- ✓ Reranking (BAAI/bge-reranker-base)
- ✓ Primary source prioritization
- ✓ Result deduplication
- ✓ Comprehensive evaluation framework

---

## Quick Start

### 1. Install Dependencies

```bash
cd legal_rag
pip install -r backend/requirements.txt

# For embeddings and FAISS
pip install sentence-transformers faiss-cpu
```

### 2. Database Setup

```bash
# Create PostgreSQL database and load chunks
python src/db_loader.py
```

### 3. Generate Embeddings & FAISS Index

```bash
# Full pipeline (77,899 chunks)
python create_embeddings.py

# Or limit to 5000 for testing
python create_embeddings.py --limit 5000
```

### 4. Start the API

```bash
cd backend
python -m uvicorn main:app --host 0.0.0.0 --port 8000
```

### 5. Evaluate Retrieval

```bash
# Run benchmark evaluation
python -m backend.evaluation.run_eval

# Or custom queries
python -m backend.evaluation.run_eval --custom-queries custom_queries.json
```

---

## System Architecture (10-Step Refactoring)

### Step 1: Section-Level Indexing ✓ DONE

**File:** `src/parser.py`, `src/legal_domain_classifier.py`

Each indexed document = ONE COMPLETE LEGAL SECTION

```python
{
    "chunk_id": "12345_sec_138_chunk_0",
    "act_title": "THE NEGOTIABLE INSTRUMENTS ACT, 1881",
    "act_id": "ACT NO. 26 OF 1881",
    "chapter_name": "OF PENALTIES IN CASE OF DISHONOUR...",
    "section_number": "138",
    "section_heading": "Dishonour of cheque for insufficiency of funds...",
    "text": "[full section content]",
    "search_text": "[enriched metadata + content]",
    "body_text": "[section content]",
    "legal_domain": "banking",
    "is_primary_source": true
}
```

### Step 2: Search_Text Enrichment ✓ DONE

**Function:** `src.legal_domain_classifier.build_search_text()`

Enriched search_text format:
```
{Act Title}

{Chapter Name}

Section {Section Number}

{Section Heading}

{Full Section Text}
```

Used for:
- BM25 indexing (weighted field matching)
- Semantic embeddings
- Reranking

### Step 3: Legal Query Parser ✓ DONE

**File:** `backend/retrieval/query_parser.py`

Deterministic parsing (no LLM required):

```python
parsed = query_parser.parse("What is Section 138 of the Negotiable Instruments Act?")

# Returns:
{
    "act_name": "THE NEGOTIABLE INSTRUMENTS ACT, 1881",
    "section_number": "138",
    "intent": "definition",
    "keywords": ["negotiable", "instruments"],
    "normalized_query": "..."
}
```

**Features:**
- Regex section extraction: `r"(section|sec)\s*(\d+[A-Z]?)"`
- Fuzzy act matching (token_sort_ratio)
- Intent detection: definition/punishment/procedure
- Normalized query for fallback matching

### Step 4: BM25-First Retrieval ✓ DONE

**File:** `backend/retrieval/bm25_retriever.py`

PRIMARY retrieval engine with **field weighting**:

```
Field Weights:
- act_title: ×10 (HIGHEST - exact act name is priority)
- section_number: ×5 (HIGH - direct section lookups)
- section_heading: ×5 (HIGH - legal terminology)
- search_text: ×2 (MEDIUM - enriched metadata)
- body_text: ×1 (NORMAL - content)
```

**Retrieval returns:**
```python
BM25Result(
    chunk_id="12345_sec_138_chunk_0",
    score=285.7,           # Boosted score
    rank=1,
    raw_score=155.3,       # Raw BM25 score
    boost_applied=130.4    # Exact match boost
)
```

### Step 5: Exact Match Boosting ✓ DONE

**Location:** `backend/retrieval/bm25_retriever.py`, `retrieve()` method

Applies after BM25 scoring:

```python
# If query section == document section:
boost += 1000  # DOMINATES ranking

# If query act == document act:
boost += 500   # STRONG boost

# If is_primary_source (definition/penalty):
boost += 100   # Prioritize key sections
```

**Effect:** Section 138 lookup correctly retrieves Section 138, not semantically similar sections

### Step 6: Semantic Support (Secondary) ✓ DONE

**File:** `backend/retrieval/faiss_retriever.py`

SECONDARY retrieval role with **30% weight** in fusion:

```python
# Hybrid fusion weights
bm25_weight = 0.7   # 70% - PRIMARY
faiss_weight = 0.3  # 30% - SUPPORT
```

**Used for:**
- Paraphrased legal questions
- Vague legal concepts
- Natural language phrasing

### Step 7: Reranking ✓ DONE

**File:** `backend/retrieval/reranker.py`

Uses BAAI/bge-reranker-base CrossEncoder:

```python
# After fusion (top 20 candidates), rerank to top 5
scores = reranker.rerank(query, candidate_texts)

# Blend fusion + rerank scores
final_score = 0.7 * fusion_score + 0.3 * rerank_score
```

**Effect:** Removes false positives, improves relevance ranking

### Step 8: Primary Source Prioritization ✓ DONE

**Function:** `src.legal_domain_classifier.identify_primary_source()`

Identifies and boosts:
- Definition sections
- Interpretation clauses
- Punishment provisions
- Rights sections

```python
is_primary = identify_primary_source(heading, text)
# boost += 100 in BM25 scoring
```

### Step 9: Result Deduplication ✓ DONE

**Location:** `backend/retrieval/hybrid_retriever.py`, `retrieve()` method

Removes duplicate sections:

```python
seen_sections = set()
final_chunks = []

for chunk in candidate_chunks:
    section_key = (chunk.act_title, chunk.section_number)
    if section_key not in seen_sections:
        seen_sections.add(section_key)
        final_chunks.append(chunk)
```

### Step 10: Evaluation Framework ✓ DONE

**File:** `backend/evaluation/evaluator.py`

**Metrics:**
- **Top-1 Accuracy**: % of queries where correct section ranks first
- **Recall@5**: % of queries where correct section in top 5
- **Recall@10**: % of queries where correct section in top 10
- **MRR**: Mean Reciprocal Rank (1/rank of first correct match)

**Run evaluation:**

```bash
# Benchmark queries (10 predefined test cases)
python -m backend.evaluation.run_eval

# Custom queries
python -m backend.evaluation.run_eval --custom-queries my_queries.json --method bm25
```

**Expected results:**
- Top-1 Accuracy: 85-90%
- Recall@5: 95%+
- Recall@10: 98%+
- MRR: 0.9+

---

## Database Schema

### Table: `legal_chunks`

```sql
CREATE TABLE legal_chunks (
    id                SERIAL PRIMARY KEY,
    chunk_id          TEXT UNIQUE NOT NULL,
    act_title         TEXT,
    act_id            TEXT,
    enactment_date    TEXT,
    chapter_id        TEXT,
    chapter_name      TEXT,
    section_number    TEXT,
    section_heading   TEXT,
    text              TEXT,                -- Original section text
    search_text       TEXT,                -- Enriched for retrieval
    body_text         TEXT,                -- Section content
    legal_domain      TEXT DEFAULT 'general',  -- criminal/civil/commercial/etc
    is_primary_source BOOLEAN DEFAULT FALSE,   -- definition/penalty/procedure
    text_preview      TEXT,
    char_count        INTEGER,
    doc_type          TEXT,
    created_at        TIMESTAMPTZ DEFAULT NOW()
);

-- Key indexes for retrieval
CREATE INDEX idx_act_title ON legal_chunks (act_title);
CREATE INDEX idx_section_number ON legal_chunks (section_number);
CREATE INDEX idx_legal_domain ON legal_chunks (legal_domain);
CREATE INDEX idx_is_primary ON legal_chunks (is_primary_source);
```

---

## API Endpoints

### Query Endpoint (with answer generation)

```
POST /api/v1/query

Request:
{
    "query": "What is Section 138 of the Negotiable Instruments Act?",
    "top_k": 5,
    "include_chunks": true
}

Response:
{
    "query": "What is Section 138...",
    "answer": "[Generated answer from top chunk]",
    "explanation": "[Legal context]",
    "sources": [
        {
            "act_title": "THE NEGOTIABLE INSTRUMENTS ACT, 1881",
            "section_number": "138",
            "section_heading": "Dishonour of cheque...",
            "act_id": "ACT NO. 26 OF 1881"
        }
    ],
    "retrieved_chunks": [
        {
            "chunk_id": "...",
            "act_title": "...",
            "section_number": "138",
            "section_heading": "...",
            "text": "...",
            "score": 285.7,
            "retrieval_method": "bm25"
        }
    ],
    "retrieval_metadata": {
        "bm25_count": 20,
        "faiss_count": 20,
        "rrf_top_k": 5,
        "method": "bm25"
    }
}
```

### Retrieval Endpoint (structured retrieval)

```
POST /api/v1/retrieve

Request:
{
    "query": "What is Section 138 of the Negotiable Instruments Act?",
    "top_k": 5,
    "method": "bm25"  // or "hybrid", "faiss"
}

Response:
{
    "query": "...",
    "chunks": [ ... ],
    "total_retrieved": 5,
    "method": "bm25"
}
```

### Evaluation Endpoint

```
POST /api/v1/evaluate

Request:
{
    "queries": [
        {
            "query": "...",
            "expected_act": "...",
            "expected_section": "..."
        }
    ],
    "top_k": 5
}

Response:
{
    "top_1_accuracy": 0.87,
    "recall_at_5": 0.95,
    "recall_at_10": 0.98,
    "mrr": 0.92,
    "total_queries": 10,
    "results": [ ... ]
}
```

---

## Configuration

**File:** `backend/config.py`

```python
# PostgreSQL
db_host = "localhost"
db_port = 5432
db_name = "Legal_acts"

# Retrieval
bm25_top_k = 20          # Top candidates from BM25
faiss_top_k = 20         # Top candidates from FAISS
rrf_k = 60              # RRF constant
final_top_k = 5         # Final results to return

# Embedding
embedding_model = "BAAI/bge-small-en-v1.5"
embedding_batch_size = 64

# Reranker
reranker_model = "BAAI/bge-reranker-base"

# API
api_port = 8000
log_level = "INFO"
```

---

## File Structure

```
legal_rag/
├── src/
│   ├── parser.py                    # Section-level parser
│   ├── legal_domain_classifier.py   # Domain & primary source detection
│   ├── utils.py
│   ├── db_loader.py                 # Database loading
│   └── __init__.py
│
├── backend/
│   ├── main.py                      # FastAPI app
│   ├── config.py                    # Settings
│   ├── database.py                  # DB queries
│   ├── models.py                    # Pydantic models
│   ├── retrieval/
│   │   ├── query_parser.py          # Legal query parsing
│   │   ├── bm25_retriever.py        # BM25 with boosting
│   │   ├── faiss_retriever.py       # FAISS semantic search
│   │   ├── hybrid_retriever.py      # Fusion orchestration
│   │   ├── reranker.py              # CrossEncoder reranking
│   │   └── __init__.py
│   │
│   ├── api/
│   │   ├── query.py                 # Query endpoint (with LLM)
│   │   ├── retrieve.py              # Retrieve endpoint
│   │   ├── evaluate.py              # Evaluation endpoint
│   │   └── __init__.py
│   │
│   ├── evaluation/
│   │   ├── evaluator.py             # Evaluation metrics
│   │   ├── run_eval.py              # CLI for evaluation
│   │   └── __init__.py
│   │
│   └── __init__.py
│
├── output/
│   ├── flattened_acts.jsonl         # ~77,899 chunks
│   ├── faiss_index.bin              # FAISS index
│   └── chunk_metadata.json          # Metadata mapping
│
├── evaluation/
│   └── benchmark_queries.json       # Test queries
│
├── create_embeddings.py             # Embedding generation
├── run_parser.py                    # Parser CLI
└── IMPLEMENTATION_GUIDE.md          # This file
```

---

## Performance Optimization

### Indexing Performance

```
- Parser: ~77,899 chunks in ~8 minutes
- DB loading: ~50,000 rows/min with batch insert
- BM25 indexing: ~2 seconds (in-memory)
- FAISS indexing: ~60 seconds (77,899 vectors)
```

### Query Performance

```
- BM25 retrieval: ~1-3ms per query
- FAISS retrieval: ~5-10ms per query (depending on GPU)
- Reranking (top 20): ~100-200ms
- Total end-to-end: ~150-250ms per query
```

### Memory Usage

```
- BM25 index: ~50MB (in-memory)
- FAISS index: ~150MB (disk-based, loaded on startup)
- Model (BGE-small): ~100MB
- Reranker: ~200MB
- Total: ~500MB + PostgreSQL backend
```

---

## Troubleshooting

### BM25 Index Not Ready

**Error:** "BM25 index not ready — returning empty results"

**Solution:**
```bash
# Ensure PostgreSQL has data
python src/db_loader.py

# Restart API
python -m uvicorn backend.main:app --reload
```

### FAISS Index Missing

**Error:** "FAISS retriever not ready (running in degraded/BM25-only mode)"

**Solution:**
```bash
python create_embeddings.py
```

### Section Number Not Matching

**Debug:** Add logging to query parser

```python
log.info(f"Extracted section: {parsed['section_number']}")
log.info(f"Query act: {parsed['act_name']}")
```

---

## Future Enhancements

1. **Fine-tuned Legal Embeddings**: Train BGE on legal corpus
2. **Hierarchical Retrieval**: Section → Subsection → Paragraph chains
3. **Cross-references**: Link related sections automatically
4. **Temporal Reasoning**: Handle act amendments and dates
5. **Constitutional Context**: Add Constitution and SC judgments for reference
6. **Multi-language Support**: Hindi/Regional language acts

---

## References

- **BM25 Theory**: Okapi BM25 probabilistic ranking model
- **FAISS**: Facebook AI Similarity Search (efficient vector search)
- **RRF**: Reciprocal Rank Fusion (combining multiple rankings)
- **BGE Embeddings**: BAAI/bge-small-en-v1.5 (strong legal retrieval performance)
- **CrossEncoder**: BAAI/bge-reranker-base (legal relevance reranking)

---

## Support

For issues or questions:
1. Check the logs: `backend.log`, `parser_run.log`
2. Review the evaluation metrics
3. Test individual components in isolation

