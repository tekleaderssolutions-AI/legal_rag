"""
migrate_add_text.py
-------------------
Adds a full `text` column to the legal_chunks table in PostgreSQL
and backfills all 77,899 rows from the flattened_acts.jsonl file.

Run once:
    python postgres/migrate_add_text.py
"""

import json
import logging
import sys
from pathlib import Path

import psycopg2
from psycopg2.extras import execute_batch

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)

DB_CONFIG = {
    "host": "localhost",
    "port": 5432,
    "user": "postgres",
    "password": "121414",
    "dbname": "Legal_acts",
}

JSONL_PATH = Path(__file__).parent.parent / "output" / "flattened_acts.jsonl"
BATCH_SIZE = 500


ALTER_SQL = """
ALTER TABLE legal_chunks
    ADD COLUMN IF NOT EXISTS text TEXT;
"""

UPDATE_SQL = """
UPDATE legal_chunks
   SET text = %(text)s
 WHERE chunk_id = %(chunk_id)s;
"""


def main():
    log.info("Connecting to PostgreSQL...")
    conn = psycopg2.connect(**DB_CONFIG)

    with conn.cursor() as cur:
        log.info("Adding 'text' column if not exists...")
        cur.execute(ALTER_SQL)
    conn.commit()
    log.info("Column ready.")

    log.info(f"Reading JSONL: {JSONL_PATH}")
    batch = []
    total = 0

    with open(JSONL_PATH, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                batch.append({
                    "chunk_id": rec.get("chunk_id", ""),
                    "text": rec.get("text", ""),
                })
            except json.JSONDecodeError:
                continue

            if len(batch) >= BATCH_SIZE:
                with conn.cursor() as cur:
                    execute_batch(cur, UPDATE_SQL, batch, page_size=BATCH_SIZE)
                conn.commit()
                total += len(batch)
                batch.clear()
                if total % 10_000 == 0:
                    log.info(f"  Updated {total:,} rows...")

    if batch:
        with conn.cursor() as cur:
            execute_batch(cur, UPDATE_SQL, batch, page_size=BATCH_SIZE)
        conn.commit()
        total += len(batch)

    log.info(f"Done. Total rows updated: {total:,}")

    with conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM legal_chunks WHERE text IS NOT NULL;")
        filled = cur.fetchone()[0]
    log.info(f"Rows with text: {filled:,}")
    conn.close()


if __name__ == "__main__":
    main()
