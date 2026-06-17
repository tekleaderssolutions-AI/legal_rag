"""
database.py — Synchronous PostgreSQL connection pool using psycopg2.
Provides a context-manager helper and query utilities.
"""
import logging
from contextlib import contextmanager
from typing import Any, Generator

import psycopg2
import psycopg2.pool
from psycopg2.extras import RealDictCursor

from backend.config import settings

log = logging.getLogger(__name__)

# ── Connection Pool ────────────────────────────────────────────────────────────

_pool: psycopg2.pool.ThreadedConnectionPool | None = None


def init_pool(minconn: int = 2, maxconn: int = 10) -> None:
    global _pool
    _pool = psycopg2.pool.ThreadedConnectionPool(
        minconn,
        maxconn,
        host=settings.db_host,
        port=settings.db_port,
        user=settings.db_user,
        password=settings.db_pass,
        dbname=settings.db_name,
    )
    log.info(f"PostgreSQL pool initialized (min={minconn}, max={maxconn})")


def close_pool() -> None:
    global _pool
    if _pool:
        _pool.closeall()
        log.info("PostgreSQL pool closed")


@contextmanager
def get_conn() -> Generator[psycopg2.extensions.connection, None, None]:
    """Yields a connection from the pool and returns it on exit."""
    if _pool is None:
        raise RuntimeError("Database pool not initialized. Call init_pool() first.")
    conn = _pool.getconn()
    try:
        yield conn
    except Exception:
        conn.rollback()
        raise
    finally:
        _pool.putconn(conn)


# ── Query Helpers ──────────────────────────────────────────────────────────────

def fetch_all(sql: str, params: tuple | None = None) -> list[dict[str, Any]]:
    with get_conn() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(sql, params)
            return [dict(row) for row in cur.fetchall()]


def fetch_one(sql: str, params: tuple | None = None) -> dict[str, Any] | None:
    with get_conn() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(sql, params)
            row = cur.fetchone()
            return dict(row) if row else None


def fetch_scalar(sql: str, params: tuple | None = None) -> Any:
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            row = cur.fetchone()
            return row[0] if row else None


def _column_exists(table_name: str, column_name: str) -> bool:
    sql = """
        SELECT 1
          FROM information_schema.columns
         WHERE table_schema = 'public'
           AND table_name = %s
           AND column_name = %s
    """
    return fetch_scalar(sql, (table_name, column_name)) == 1


def get_chunks_by_ids(chunk_ids: list[str]) -> list[dict[str, Any]]:
    """Fetch full chunk records from PostgreSQL by chunk_id list."""
    if not chunk_ids:
        return []

    has_search_text = _column_exists("legal_chunks", "search_text")
    has_is_primary = _column_exists("legal_chunks", "is_primary_source")
    has_legal_domain = _column_exists("legal_chunks", "legal_domain")
    has_body_text = _column_exists("legal_chunks", "body_text")

    search_clause = "search_text" if has_search_text else "text AS search_text"
    primary_clause = "is_primary_source" if has_is_primary else "FALSE AS is_primary_source"
    domain_clause = "legal_domain" if has_legal_domain else "'general' AS legal_domain"
    body_clause = "body_text" if has_body_text else "text AS body_text"

    sql = f"""
        SELECT chunk_id, act_title, act_id, enactment_date,
               chapter_id, chapter_name, section_number, section_heading,
               text, {search_clause}, {body_clause}, {domain_clause}, {primary_clause}, doc_type
          FROM legal_chunks
         WHERE chunk_id = ANY(%s)
    """

    return fetch_all(sql, (chunk_ids,))


def get_all_texts_for_bm25() -> list[dict[str, Any]]:
    """Fetch structured chunk fields for building the weighted BM25 index.
    Uses search_text (enriched) when available, otherwise falls back to raw text.
    Also provides defaults when optional schema columns are missing."""
    has_search_text = _column_exists("legal_chunks", "search_text")
    has_is_primary = _column_exists("legal_chunks", "is_primary_source")
    has_legal_domain = _column_exists("legal_chunks", "legal_domain")

    if has_search_text:
        source_text = "search_text AS text"
        where_clause = "search_text IS NOT NULL AND search_text != ''"
    else:
        source_text = "text"
        where_clause = "text IS NOT NULL AND text != ''"

    if has_is_primary:
        primary_clause = "is_primary_source"
    else:
        primary_clause = "FALSE AS is_primary_source"

    if has_legal_domain:
        domain_clause = "legal_domain"
    else:
        domain_clause = "'general' AS legal_domain"

    sql = f"""
        SELECT chunk_id, act_title, section_heading, section_number,
               {source_text}, {primary_clause}, {domain_clause}
          FROM legal_chunks
         WHERE {where_clause}
         ORDER BY id
    """

    log.info("Loading all texts from PostgreSQL for BM25 indexing...")
    rows = fetch_all(sql)
    log.info(f"Loaded {len(rows):,} rows for BM25")
    return rows


def ping() -> bool:
    """Returns True if DB is reachable."""
    try:
        result = fetch_scalar("SELECT 1")
        return result == 1
    except Exception as e:
        log.error(f"DB ping failed: {e}")
        return False
