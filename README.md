# Deeply Nested Recursive Legal Parser for Legal RAG

A production-grade, highly scalable, and memory-efficient data engineering pipeline designed to convert deeply nested legislation Act JSON files into a flat, index-ready JSONL format suitable for downstream Legal RAG systems (using FAISS, hybrid search, and dense embedding models).

---

## 📂 Project Structure

```
legal_rag/
│
├── annotatedCentralActs/          # 858 deeply nested source JSON files
│
├── output/                        # Directory for flat JSONL output
│   ├── sample_output.jsonl        # A small subset of 240 chunks from 5 sample Acts
│   └── flattened_acts.jsonl       # Full flat JSONL file (77,899 chunks)
│
├── src/                           # Core parser logic
│   ├── __init__.py
│   ├── parser.py                  # Tree-based RecursiveLegalParser implementation
│   └── utils.py                   # Formatting, regex normalization, and text cleaning helpers
│
├── run_parser.py                  # Entrypoint CLI script to execute the pipeline
├── create_embeddings.py           # BGE-small embeddings & FAISS index generator script
├── parser_run.log                 # execution logs
└── README.md                      # Detailed technical guide (this file)
```

---

## ⚡ Technical Highlights & Design

### 1. Tree-based Structural Modeling
Legal clauses have irregular nesting levels. We model each section's contents as a hierarchical tree using the `LegalNode` structure:
- **Leaf Nodes**: Plain text paragraphs or lowest-level list items (e.g., `(a)`, `(i)`).
- **Branch Nodes**: Clauses that contain both descriptive text and further nested subclauses (e.g., `Explanation.—...` containing a nested list).

### 2. Smart Chunking & Tree-Splitting Threshold
To optimize retrieval quality for vector databases, we avoid blindly splitting text at arbitrary lengths. Instead, we use a hybrid semantic splitting strategy:
* **Cohesive Small Sections**: If the entire section's text (including all recursive subclauses) fits under `max_chars` (default `1500` characters, approx. 250 words), we emit exactly **one** single chunk for that section.
* **Recursive Large Sections**: If a section exceeds the limit, we recursively traverse its tree and split it at paragraph or clause boundaries.

### 3. Parent Context Propagation (Semantic Legal Meaning)
If a section is split into multiple subclauses, retrieving a single subclause out of context (e.g., `"(b) the breach consists in unreasonable delay..."`) would cause dense retrieval to fail. The parser automatically keeps track of the parent hierarchical path and propagates it:
$$\text{Chunk Text} = \text{[Section Header]} + \text{[Parent Context Sentence(s)]} + \text{[Subclause Text]}$$
For example, a subclause chunk will be formatted as:
> `Section 23. Liability for breach of trust. A trustee committing a breach of trust is not liable to pay interest except in the following cases:— (b) where the breach consists in unreasonable delay in paying trust-money to the beneficiary;`

### 4. Advanced Multi-Schema Support
The parser automatically detects and normalizes three diverse layouts found in Indian central acts:
- **Direct Sections**: Top-level `Sections` key.
- **Chapter / Part Nesting**: Chapter or Part keys are detected, and their ID and Name are fully normalized to `chapter_id` and `chapter_name` (preserving top-level loose sections as well).
- **Preamble and Definitions**: Special treatment to wrap and parse `Act Definition` fields into distinct preamble chunks, making legislative intent searchable.

### 5. Dense Embeddings & Aligned FAISS Vector Database
We build a corresponding dense vector database using `BAAI/bge-small-en-v1.5` and `FAISS`:
- **Inner Product Cosine Similarity**: Chunks are L2-normalized upon encoding, making FAISS Inner Product (`faiss.IndexFlatIP`) mathematically identical to Cosine Similarity.
- **Aligned Metadata Storage**: Exact chunk indices are stored in a parallel `chunk_metadata.json` metadata index, enabling instant O(1) text lookup when FAISS returns nearest-neighbor indices.
- **Instruction Querying**: Auto-appends BGE instruction query prefix `"Represent this sentence for searching relevant passages: "` to retrieval queries for maximum accuracy.

---

## 🚀 Execution & Usage

### Step 1: Flatten Nesting (Acts -> Chunks JSONL)
You can run the pipeline with custom arguments through the CLI script `run_parser.py`:

```bash
# Run the pipeline with default parameters
python run_parser.py

# Customize the character limit and output destinations
python run_parser.py \
  --input-dir annotatedCentralActs \
  --output-file output/flattened_acts.jsonl \
  --max-chars 2000 \
  --sample-size 10
```

### Step 2: Generate BGE-Small Embeddings & FAISS Index
Create dense embeddings and build the Inner Product similarity index using `create_embeddings.py`:

```bash
# Run on a 1000-chunk limit to test locally
python create_embeddings.py --limit 1000

# Run on the entire dataset (77,899 chunks)
python create_embeddings.py
```

### CLI Options for Embedding Generation:
* `--input-file`: Flat JSONL chunks file (default: `output/flattened_acts.jsonl`).
* `--output-dir`: Output folder to save index and metadata (default: `output`).
* `--limit`: Number of chunks to process (defaults to all chunks).
* `--batch-size`: Batch size for SentenceTransformer encoding (default: `128`).
* `--test-query`: A query to test retrieval immediately upon index completion.

---

## 📊 Pipeline Metrics

### 1. Parsing Statistics
The parser processed all 858 Acts with the following production statistics:
- **Total Acts Processed**: 858
- **Parsing Success Rate**: 100.00% (0 failures)
- **Total Chunks Generated**: 77,899 chunks
- **Average Chunks per Act**: 90.79 chunks
- **Total Elapsed Time**: 19.83 seconds

### 2. Retrieval Validation Run (BGE-Small + FAISS)
A validation test query `"compensation for death by wrongful act in Fatal Accidents Act"` against the built index yielded high semantic matches:
1. **Result #1 (Similarity Score: 0.7941)**: Section 1A of `THE FATAL ACCIDENTS ACT, 1855` (Occasioned death by actionable wrong).
2. **Result #2 (Similarity Score: 0.7507)**: Section 1 of `THE FATAL ACCIDENTS ACT, 1855` (Short title and extent).
3. **Result #3 (Similarity Score: 0.7254)**: Preamble of `THE FATAL ACCIDENTS ACT, 1855`.

