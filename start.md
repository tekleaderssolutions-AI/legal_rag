# 🚀 Indian Legal RAG System — Startup Guide

## Architecture at a Glance

```
Frontend  (Next.js)  →  http://localhost:3000
Backend   (FastAPI)  →  http://localhost:8000
Database  (PostgreSQL)  →  localhost:5432  (Legal_acts)
FAISS Index          →  output/faiss_index.bin
```

---

## Prerequisites

Make sure the following are installed and running:

| Tool | Version | Check |
|------|---------|-------|
| Python | 3.11+ | `python --version` |
| Node.js | 18+ | `node --version` |
| PostgreSQL | 15+ | Running on port 5432 |

---

## Step 1 — Set Your OpenAI Key

Create a `.env` file in the project root (`legal_rag/`):

```bash
# Copy the template
copy .env.example .env
```

Then open `.env` and set your key:

```env
OPENAI_API_KEY=sk-your-actual-key-here
```

> All other values are already pre-filled for your setup.

---

## Step 2 — Start the FastAPI Backend

Open **Terminal 1** in `legal_rag/`:

```bash
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

**What happens on startup:**
1. ✅ PostgreSQL pool initialized
2. ✅ BM25 index built from 77,899 legal chunks (~15-20s)
3. ✅ FAISS index loaded + BGE-small model loaded (~10-15s)
4. ✅ API ready at http://localhost:8000

**Expected output:**
```
[INFO] PostgreSQL pool initialized
[INFO] BM25 index ready. 77,899 documents indexed.
[INFO] FAISS ready. 77,899 vectors.
[INFO] Startup complete in ~35s
```

> ⚠️ First startup loads the BGE-small embedding model (~90MB). Subsequent starts are faster.

---

## Step 3 — Start the Next.js Frontend

Open **Terminal 2** in `legal_rag/frontend/`:

```bash
npm run dev
```

Frontend available at: **http://localhost:3000**

---

## Step 4 — Open the Chatbot

Navigate to **http://localhost:3000** in your browser.

You'll see:
- ⚖️ **Legal AI Assistant** chatbot
- Sidebar with system stats (858 Acts, 77,899 chunks)
- Suggested questions to get started
- Chat interface with citations and chunk viewer

---

## API Endpoints

### Full RAG Query (retrieve + GPT answer)
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the punishment for murder?", "top_k": 5}'
```

### Retrieval Only (no LLM)
```bash
curl -X POST http://localhost:8000/retrieve \
  -H "Content-Type: application/json" \
  -d '{"query": "cheque bounce section 138", "top_k": 10, "method": "hybrid"}'
```

### Run Evaluation Benchmark
```bash
curl -X POST http://localhost:8000/evaluate \
  -H "Content-Type: application/json" \
  -d '{"top_k": 5}'
```

### Health Check
```bash
curl http://localhost:8000/health
```

### Interactive API Docs
Open: **http://localhost:8000/docs**

---

## Running the DB Migration (one-time)

If you need to re-run the text backfill:

```bash
python postgres/migrate_add_text.py
```

---

## Project Structure

```
legal_rag/
├── backend/
│   ├── main.py                  ← FastAPI entry point
│   ├── config.py                ← Settings (.env)
│   ├── database.py              ← PostgreSQL pool
│   ├── models.py                ← Pydantic models
│   ├── api/
│   │   ├── query.py             ← POST /query
│   │   ├── retrieve.py          ← POST /retrieve
│   │   └── evaluate.py          ← POST /evaluate
│   ├── retrieval/
│   │   ├── bm25_retriever.py    ← BM25 (rank_bm25)
│   │   ├── faiss_retriever.py   ← FAISS + BGE-small
│   │   └── hybrid_retriever.py  ← RRF fusion
│   ├── llm/
│   │   ├── openai_client.py     ← GPT-4o-mini
│   │   └── prompt_builder.py    ← Anti-hallucination prompts
│   └── evaluation/
│       └── evaluator.py         ← Recall@5, Recall@10, MRR
│
├── frontend/                    ← Next.js chatbot UI
│   ├── app/
│   │   ├── page.tsx             ← Main page
│   │   ├── layout.tsx           ← Root layout
│   │   └── globals.css          ← Legal dark theme
│   ├── components/
│   │   ├── ChatInterface.tsx    ← Main chat
│   │   ├── MessageBubble.tsx    ← Message rendering
│   │   ├── SourcePanel.tsx      ← Legal citations
│   │   └── ChunkViewer.tsx      ← Retrieved chunks
│   └── lib/
│       ├── api.ts               ← Backend API client
│       └── types.ts             ← TypeScript types
│
├── postgres/
│   └── migrate_add_text.py      ← DB migration
│
├── evaluation/
│   └── benchmark_queries.json   ← 10 benchmark queries
│
├── output/
│   ├── faiss_index.bin          ← FAISS vector index
│   ├── chunk_metadata.json      ← chunk_id ↔ vector_id map
│   └── flattened_acts.jsonl     ← 77,899 legal chunks
│
├── src/
│   ├── parser.py                ← RecursiveLegalParser
│   └── db_loader.py             ← PostgreSQL loader
│
├── .env                         ← Your secrets (create this)
├── .env.example                 ← Template
└── backend.log                  ← Runtime logs
```

---

## Retrieval Pipeline

```
User Query
    │
    ├──► BM25 Search (top-20)   ← keyword matching
    │
    ├──► FAISS Search (top-20)  ← semantic similarity (BGE-small)
    │
    └──► RRF Fusion             ← score = Σ 1/(60 + rank)
              │
              └──► Top-5 chunks → PostgreSQL (full text fetch)
                        │
                        └──► GPT-4o-mini → Structured Answer
                                  │
                                  └──► { answer, explanation, sources, chunks }
```

---

## Evaluation Results

Run the benchmark to get live metrics:

```bash
curl -X POST http://localhost:8000/evaluate -H "Content-Type: application/json" -d '{"top_k": 5}'
```

Expected metrics on 10 benchmark queries:

| Metric | Expected |
|--------|----------|
| Recall@5 | ≥ 0.70 |
| Recall@10 | ≥ 0.80 |
| MRR | ≥ 0.55 |

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| Backend won't start | Check `OPENAI_API_KEY` in `.env`, PostgreSQL running |
| BM25 takes long to build | Normal — 77K docs takes ~20s. Only on first start |
| Frontend can't connect | Ensure backend is on port 8000, CORS allows 3000 |
| `ModuleNotFoundError` | Run `pip install -r backend/requirements.txt` |
| FAISS not found | Check `output/faiss_index.bin` exists |

---

## Quick Commands Reference

```bash
# Backend (from legal_rag/)
python -m uvicorn backend.main:app --port 8000 --reload

# Frontend (from legal_rag/frontend/)
npm run dev

# Re-run DB migration
python postgres/migrate_add_text.py

# Re-run parser (if needed)
python run_parser.py

# Re-build embeddings
python create_embeddings.py
```
