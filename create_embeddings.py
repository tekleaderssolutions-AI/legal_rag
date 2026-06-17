import os
import sys
import json
import time
import argparse
import logging
import numpy as np

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("embeddings_generation.log", encoding="utf-8")
    ]
)
logger = logging.getLogger("legal_embedder")

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    logger.error("sentence-transformers is not installed. Please run: pip install sentence-transformers")
    sys.exit(1)

try:
    import faiss
except ImportError:
    logger.error("faiss-cpu is not installed. Please run: pip install faiss-cpu")
    sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description="Create BGE-small Embeddings and FAISS Index for Legal RAG")
    parser.add_argument(
        "--input-file", 
        default=os.path.join("output", "flattened_acts.jsonl"), 
        help="Path to flattened JSONL chunks"
    )
    parser.add_argument(
        "--output-dir", 
        default="output", 
        help="Path to output directory to save embeddings and FAISS index"
    )
    parser.add_argument(
        "--limit", 
        type=int, 
        default=None, 
        help="Limit the number of chunks to embed (useful for testing on CPU)"
    )
    parser.add_argument(
        "--batch-size", 
        type=int, 
        default=128, 
        help="Batch size for sentence embedding generation"
    )
    parser.add_argument(
        "--test-query", 
        default="compensation for death by wrongful act in Fatal Accidents Act", 
        help="A test query to search against the built FAISS index"
    )
    
    args = parser.parse_args()
    
    # 1. Resolve paths
    input_file = os.path.abspath(args.input_file)
    output_dir = os.path.abspath(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)
    
    index_file = os.path.join(output_dir, "faiss_index.bin")
    metadata_file = os.path.join(output_dir, "chunk_metadata.json")
    
    logger.info("==================================================")
    logger.info("Starting BGE-Small Embedding & FAISS Pipeline")
    logger.info(f"Input JSONL: {input_file}")
    logger.info(f"Output FAISS Index: {index_file}")
    logger.info(f"Output Metadata: {metadata_file}")
    logger.info(f"Chunk processing limit: {args.limit}")
    logger.info(f"Encoding Batch Size: {args.batch_size}")
    logger.info("==================================================")
    
    if not os.path.exists(input_file):
        logger.error(f"Input chunks file not found: {input_file}")
        sys.exit(1)
        
    # 2. Load Chunks
    logger.info("Loading chunks from JSONL...")
    chunks = []
    with open(input_file, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            chunks.append(json.loads(line))
            if args.limit and len(chunks) >= args.limit:
                break
                
    num_chunks = len(chunks)
    logger.info(f"Loaded {num_chunks} chunks.")
    
    if num_chunks == 0:
        logger.error("No chunks to process. Exiting.")
        sys.exit(0)
        
    # 3. Load Model
    logger.info("Loading BAAI/bge-small-en-v1.5 sentence-transformer model...")
    start_load = time.time()
    try:
        model = SentenceTransformer("BAAI/bge-small-en-v1.5")
    except Exception as e:
        logger.error(f"Failed to load sentence-transformer model: {e}")
        sys.exit(1)
    logger.info(f"Model loaded successfully in {time.time() - start_load:.2f} seconds.")
    
    # 4. Generate Embeddings
    texts = [chunk["text"] for chunk in chunks]
    logger.info(f"Generating normalized BGE embeddings for {num_chunks} chunks on CPU...")
    logger.info("Note: This might take a few minutes depending on CPU performance...")
    
    start_embed = time.time()
    # normalize_embeddings=True automatically scales vectors to unit length, making IndexFlatIP equivalent to Cosine similarity
    try:
        embeddings = model.encode(
            texts, 
            batch_size=args.batch_size, 
            show_progress_bar=True, 
            normalize_embeddings=True
        )
    except Exception as e:
        logger.error(f"Failed during embedding generation: {e}")
        sys.exit(1)
        
    embed_duration = time.time() - start_embed
    logger.info(f"Generated {embeddings.shape[0]} embeddings of shape {embeddings.shape} in {embed_duration:.2f} seconds.")
    logger.info(f"Speed: {num_chunks / embed_duration:.2f} chunks/sec.")
    
    # 5. Build FAISS Index
    logger.info("Building FAISS Inner Product (Cosine Similarity) index...")
    dimension = embeddings.shape[1]
    
    # We use IndexFlatIP for Cosine similarity on normalized embeddings
    index = faiss.IndexFlatIP(dimension)
    
    # Cast embeddings to float32 (FAISS requirement)
    embeddings_f32 = embeddings.astype('float32')
    
    index.add(embeddings_f32)
    logger.info(f"FAISS index built successfully. Total elements in index: {index.ntotal}")
    
    # 6. Save FAISS index and metadata
    logger.info("Saving FAISS index to file...")
    faiss.write_index(index, index_file)
    
    logger.info("Saving chunks metadata to file...")
    with open(metadata_file, "w", encoding="utf-8") as f:
        # Save exact metadata structure aligned with FAISS index rows
        json.dump(chunks, f, ensure_ascii=False, indent=2)
        
    logger.info("FAISS index and metadata saved successfully.")
    
    # 7. Test Retrieval query
    if args.test_query:
        logger.info("--------------------------------------------------")
        logger.info(f"Running validation test query: '{args.test_query}'")
        logger.info("--------------------------------------------------")
        
        # BGE models require an instruction prefix for query embeddings to achieve optimal RAG accuracy
        query_instruction = "Represent this sentence for searching relevant passages: "
        query_text = query_instruction + args.test_query
        
        # Embed query and normalize it
        query_vector = model.encode([query_text], normalize_embeddings=True).astype('float32')
        
        # Search the index for top 3 nearest neighbors
        scores, indices = index.search(query_vector, k=3)
        
        logger.info("Top 3 Search Results:")
        for idx, (score, index_id) in enumerate(zip(scores[0], indices[0]), 1):
            matched_chunk = chunks[index_id]
            logger.info(f"\nResult #{idx} (Similarity Score: {score:.4f}):")
            logger.info(f"Act: {matched_chunk['act_title']} (ID: {matched_chunk['act_id']})")
            logger.info(f"Section {matched_chunk['section_number']}: {matched_chunk['section_heading']}")
            logger.info(f"Text Snippet: {matched_chunk['text'][:350]}...")
            
    logger.info("==================================================")
    logger.info("Embedding and Indexing pipeline complete!")
    logger.info("==================================================")

if __name__ == "__main__":
    main()
