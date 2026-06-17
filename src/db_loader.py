"""
db_loader.py
------------
Loads chunk metadata from flattened_acts.jsonl into PostgreSQL.

Schema (Legal_acts database):
  Table: legal_chunks
    id              SERIAL PRIMARY KEY
    chunk_id        TEXT UNIQUE NOT NULL
    act_title       TEXT
    act_id          TEXT
    enactment_date  TEXT
    chapter_id      TEXT
    chapter_name    TEXT
    section_number  TEXT
    section_heading TEXT
    text_preview    TEXT          -- first 500 chars of text
    char_count      INTEGER
    doc_type        TEXT
    created_at      TIMESTAMPTZ DEFAULT NOW()

Usage:
    python src/db_loader.py
"""

import json
import logging
import os
import sys
import time
from pathlib import Path

import psycopg2
from psycopg2.extras import execute_batch

# ── Config ─────────────────────────────────────────────────────────────────────
DB_CONFIG = {
    "host": "localhost",
    "port": 5432,
    "user": "postgres",
    "password": "121414",
    "dbname": "Legal_acts",
}

JSONL_PATH = Path(__file__).parent.parent / "output" / "flattened_acts.jsonl"
BATCH_SIZE = 500          # rows per execute_batch call
TEXT_PREVIEW_LEN = 500    # chars to store in text_preview column
LOG_EVERY = 5_000         # log progress every N rows

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("db_load.log", encoding="utf-8"),
    ],
)
log = logging.getLogger(__name__)


# ── DDL ────────────────────────────────────────────────────────────────────────
CREATE_DB_SQL = "CREATE DATABASE \"Legal_acts\" ENCODING 'UTF8';"

CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS legal_chunks (
    id              SERIAL PRIMARY KEY,
    chunk_id        TEXT UNIQUE NOT NULL,
    act_title       TEXT,
    act_id          TEXT,
    enactment_date  TEXT,
    chapter_id      TEXT,
    chapter_name    TEXT,
    section_number  TEXT,
    section_heading TEXT,
    text            TEXT,
    search_text     TEXT,
    body_text       TEXT,
    legal_domain    TEXT DEFAULT 'general',
    is_primary_source BOOLEAN DEFAULT FALSE,
    text_preview    TEXT,
    char_count      INTEGER,
    doc_type        TEXT,
    created_at      TIMESTAMPTZ DEFAULT NOW()
);
"""

CREATE_INDEXES_SQL = [
    'CREATE INDEX IF NOT EXISTS idx_lc_act_id ON legal_chunks (act_id);',
    'CREATE INDEX IF NOT EXISTS idx_lc_act_title ON legal_chunks (act_title);',
    'CREATE INDEX IF NOT EXISTS idx_lc_section_number ON legal_chunks (section_number);',
    'CREATE INDEX IF NOT EXISTS idx_lc_doc_type ON legal_chunks (doc_type);',
    'CREATE INDEX IF NOT EXISTS idx_lc_legal_domain ON legal_chunks (legal_domain);',
    'CREATE INDEX IF NOT EXISTS idx_lc_is_primary ON legal_chunks (is_primary_source);',
]

INSERT_SQL = """
INSERT INTO legal_chunks
    (chunk_id, act_title, act_id, enactment_date,
     chapter_id, chapter_name, section_number, section_heading,
     text, search_text, body_text, legal_domain, is_primary_source,
     text_preview, char_count, doc_type)
VALUES
    (%(chunk_id)s, %(act_title)s, %(act_id)s, %(enactment_date)s,
     %(chapter_id)s, %(chapter_name)s, %(section_number)s, %(section_heading)s,
     %(text)s, %(search_text)s, %(body_text)s, %(legal_domain)s, %(is_primary_source)s,
     %(text_preview)s, %(char_count)s, %(doc_type)s)
ON CONFLICT (chunk_id) DO UPDATE SET
    act_title       = EXCLUDED.act_title,
    act_id          = EXCLUDED.act_id,
    enactment_date  = EXCLUDED.enactment_date,
    chapter_id      = EXCLUDED.chapter_id,
    chapter_name    = EXCLUDED.chapter_name,
    section_number  = EXCLUDED.section_number,
    section_heading = EXCLUDED.section_heading,
    text            = EXCLUDED.text,
    search_text     = EXCLUDED.search_text,
    body_text       = EXCLUDED.body_text,
    legal_domain    = EXCLUDED.legal_domain,
    is_primary_source = EXCLUDED.is_primary_source,
    text_preview    = EXCLUDED.text_preview,
    char_count      = EXCLUDED.char_count,
    doc_type        = EXCLUDED.doc_type;
"""


# ── Helpers ────────────────────────────────────────────────────────────────────

def ensure_database_exists() -> None:
    """Connect to 'postgres' default DB and create Legal_acts if absent."""
    conn = psycopg2.connect(
        host=DB_CONFIG["host"],
        port=DB_CONFIG["port"],
        user=DB_CONFIG["user"],
        password=DB_CONFIG["password"],
        dbname="postgres",
    )
    conn.autocommit = True
    cur = conn.cursor()
    cur.execute("SELECT 1 FROM pg_database WHERE datname = 'Legal_acts';")
    if not cur.fetchone():
        log.info("Database 'Legal_acts' not found — creating it …")
        cur.execute(CREATE_DB_SQL)
        log.info("Database created.")
    else:
        log.info("Database 'Legal_acts' already exists.")
    cur.close()
    conn.close()


def get_connection():
    return psycopg2.connect(**DB_CONFIG)


def setup_schema(conn) -> None:
    with conn.cursor() as cur:
        cur.execute(CREATE_TABLE_SQL)
        for idx_sql in CREATE_INDEXES_SQL:
            cur.execute(idx_sql)
    conn.commit()
    log.info("Table and indexes ready.")


def row_from_record(rec: dict) -> dict:
    text = rec.get("text", "") or ""
    search_text = rec.get("search_text", "") or text
    body_text = rec.get("body_text", "") or text
    
    return {
        "chunk_id":        rec.get("chunk_id", ""),
        "act_title":       rec.get("act_title", ""),
        "act_id":          rec.get("act_id", ""),
        "enactment_date":  rec.get("enactment_date", ""),
        "chapter_id":      rec.get("chapter_id", ""),
        "chapter_name":    rec.get("chapter_name", ""),
        "section_number":  rec.get("section_number", ""),
        "section_heading": rec.get("section_heading", ""),
        "text":            text,
        "search_text":     search_text,
        "body_text":       body_text,
        "legal_domain":    rec.get("legal_domain", "general"),
        "is_primary_source": rec.get("is_primary_source", False),
        "text_preview":    text[:TEXT_PREVIEW_LEN],
        "char_count":      len(text),
        "doc_type":        rec.get("doc_type", "act"),
    }


def load_jsonl(conn, jsonl_path: Path) -> None:
    log.info(f"Reading: {jsonl_path}")
    t0 = time.time()
    batch = []
    total = 0
    errors = 0

    with open(jsonl_path, "r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                batch.append(row_from_record(rec))
            except json.JSONDecodeError as e:
                log.warning(f"Line {line_no}: JSON parse error — {e}")
                errors += 1
                continue

            if len(batch) >= BATCH_SIZE:
                with conn.cursor() as cur:
                    execute_batch(cur, INSERT_SQL, batch, page_size=BATCH_SIZE)
                conn.commit()
                total += len(batch)
                batch.clear()
                if total % LOG_EVERY == 0:
                    elapsed = time.time() - t0
                    log.info(f"  Inserted {total:,} rows … ({elapsed:.1f}s elapsed)")

    # flush remaining
    if batch:
        with conn.cursor() as cur:
            execute_batch(cur, INSERT_SQL, batch, page_size=BATCH_SIZE)
        conn.commit()
        total += len(batch)

    elapsed = time.time() - t0
    log.info(f"Done. Total rows inserted/upserted: {total:,} | Errors: {errors} | Time: {elapsed:.1f}s")


def print_summary(conn) -> None:
    with conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM legal_chunks;")
        total = cur.fetchone()[0]
        cur.execute("SELECT COUNT(DISTINCT act_id) FROM legal_chunks;")
        acts = cur.fetchone()[0]
        cur.execute(
            "SELECT doc_type, COUNT(*) FROM legal_chunks GROUP BY doc_type ORDER BY COUNT(*) DESC;"
        )
        by_type = cur.fetchall()

    log.info("── Summary ──────────────────────────────")
    log.info(f"  Total chunks in DB : {total:,}")
    log.info(f"  Distinct Acts      : {acts:,}")
    log.info("  By doc_type:")
    for dtype, cnt in by_type:
        log.info(f"    {dtype or 'NULL':<20} {cnt:,}")
    log.info("─────────────────────────────────────────")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    if not JSONL_PATH.exists():
        log.error(f"JSONL not found: {JSONL_PATH}")
        sys.exit(1)

    log.info("=== Legal Acts → PostgreSQL Loader ===")

    # 1. Ensure DB exists
    ensure_database_exists()

    # 2. Connect and set up schema
    conn = get_connection()
    try:
        setup_schema(conn)

        # 3. Load data
        load_jsonl(conn, JSONL_PATH)

        # 4. Print summary
        print_summary(conn)

    finally:
        conn.close()

    log.info("All done ✓")


if __name__ == "__main__":
    main()
