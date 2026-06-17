import os
import sys
import json
import logging
from pathlib import Path

# Add backend dir to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from backend.config import settings
from backend.database import init_pool, close_pool, fetch_all

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

def rebuild_faiss():
    init_pool()
    try:
        log.info("Fetching all chunks from PostgreSQL...")
        sql = """
            SELECT chunk_id, act_title, chapter_name, section_number, section_heading, text
            FROM legal_chunks
            WHERE text IS NOT NULL AND text != ''
            ORDER BY id
        """
        rows = fetch_all(sql)
        log.info(f"Loaded {len(rows):,} chunks.")

        if not rows:
            log.warning("No chunks found. Aborting.")
            return

        full_texts = []
        heading_texts = []
        metadata_list = []

        for row in rows:
            act_title = row.get("act_title") or ""
            chapter_name = row.get("chapter_name") or ""
            section_number = row.get("section_number") or ""
            section_heading = row.get("section_heading") or ""
            body_text = row.get("text") or ""

            # Step 1: Full section embeddings include heading, act context, and body
            full_text = f"{act_title}\n{chapter_name}\nSection {section_number}\n{section_heading}\n{body_text}".strip()
            full_texts.append(full_text)

            # Step 2: Heading-only embeddings focus on the legal section heading
            heading_text = section_heading.strip() or f"{act_title} Section {section_number}".strip()
            heading_texts.append(heading_text)

            metadata_list.append({"chunk_id": row["chunk_id"]})

        log.info(f"Loading embedding model: {settings.embedding_model}")
        model = SentenceTransformer(settings.embedding_model)

        log.info("Computing full section embeddings...")
        full_embeddings = model.encode(
            full_texts,
            normalize_embeddings=True,
            batch_size=settings.embedding_batch_size,
            show_progress_bar=True
        ).astype(np.float32)

        log.info("Computing heading-only embeddings...")
        heading_embeddings = model.encode(
            heading_texts,
            normalize_embeddings=True,
            batch_size=settings.embedding_batch_size,
            show_progress_bar=True
        ).astype(np.float32)

        # Ensure output directory exists
        out_dir = Path(settings.faiss_index_path).parent
        out_dir.mkdir(parents=True, exist_ok=True)

        log.info("Building FAISS indexes...")
        dimension = full_embeddings.shape[1]
        full_index = faiss.IndexFlatIP(dimension)
        full_index.add(full_embeddings)

        heading_index = faiss.IndexFlatIP(dimension)
        heading_index.add(heading_embeddings)

        log.info(f"Saving FAISS index to {settings.faiss_index_path}")
        faiss.write_index(full_index, settings.faiss_index_path)

        log.info(f"Saving heading FAISS index to {settings.heading_faiss_index_path}")
        faiss.write_index(heading_index, settings.heading_faiss_index_path)

        log.info(f"Saving chunk metadata to {settings.chunk_metadata_path}")
        with open(settings.chunk_metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata_list, f, indent=2)

        log.info("Rebuild complete!")
    finally:
        close_pool()

if __name__ == "__main__":
    rebuild_faiss()
