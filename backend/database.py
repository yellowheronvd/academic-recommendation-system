from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Iterator, Optional
from urllib.parse import urlsplit, urlunsplit

from dotenv import load_dotenv

try:
    import psycopg
    from pgvector import Vector
    from pgvector.psycopg import register_vector
except ModuleNotFoundError:
    psycopg = None
    Vector = None
    register_vector = None


VECTOR_DIMENSION = 1024
PROJECT_ROOT = Path(__file__).resolve().parents[1]

load_dotenv(PROJECT_ROOT / ".env")


def _require_postgres_dependencies() -> None:
    if psycopg is None or register_vector is None:
        raise RuntimeError(
            "PostgreSQL dependencies are not installed. Run: pip install -r requirements.txt"
        )


def get_database_url(database_url: Optional[str] = None) -> str:
    """Return the configured PostgreSQL connection URL."""
    url = database_url or os.getenv("DATABASE_URL")
    if not url:
        raise RuntimeError(
            "DATABASE_URL is not configured. Set it in .env or the environment, "
            "or pass --database-url to the maintenance script. Example: "
            "postgresql://user:password@localhost:5432/academic_recommendation"
        )

    if url.lower().endswith(".db") or url.lower().startswith("file:"):
        raise RuntimeError(
            "SQLite database paths are no longer supported at runtime. "
            "Set DATABASE_URL to a PostgreSQL connection string."
        )

    return url


def redact_database_url(database_url: Optional[str] = None) -> str:
    """Return a password-redacted database URL for logs."""
    url = get_database_url(database_url)
    parsed = urlsplit(url)
    if not parsed.password:
        return url

    username = parsed.username or ""
    hostname = parsed.hostname or ""
    port = f":{parsed.port}" if parsed.port else ""
    netloc = f"{username}:***@{hostname}{port}"
    return urlunsplit((parsed.scheme, netloc, parsed.path, parsed.query, parsed.fragment))


def get_connection(database_url: Optional[str] = None, *, autocommit: bool = False) -> "psycopg.Connection":
    """Open a PostgreSQL connection and register pgvector adapters."""
    _require_postgres_dependencies()
    conn = psycopg.connect(get_database_url(database_url), autocommit=autocommit)
    try:
        register_vector(conn)
    except psycopg.Error:
        if not conn.autocommit:
            conn.rollback()
    return conn


@contextmanager
def db_connection(database_url: Optional[str] = None, *, autocommit: bool = False) -> Iterator["psycopg.Connection"]:
    conn = get_connection(database_url, autocommit=autocommit)
    try:
        yield conn
    finally:
        conn.close()


def cosine_similarity_score(distance: Optional[float]) -> float:
    """Convert pgvector cosine distance into a bounded display score."""
    if distance is None:
        return 0.0
    return max(0.0, min(1.0, 1.0 - float(distance)))


def to_pgvector(vector_value):
    """Wrap Python/numpy vectors so psycopg binds them as pgvector, not float arrays."""
    _require_postgres_dependencies()
    if isinstance(vector_value, Vector):
        return vector_value
    return Vector(vector_value)


def initialize_schema(conn: "psycopg.Connection") -> None:
    """Create the PostgreSQL schema required by the application."""
    _require_postgres_dependencies()
    with conn.cursor() as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
    conn.commit()
    register_vector(conn)

    statements = [
        """
        CREATE TABLE IF NOT EXISTS papers (
            paper_id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            keywords TEXT,
            publish_time TEXT,
            venue TEXT,
            vector_id INTEGER,
            created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
            original_author TEXT
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS scholars (
            scholar_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            department TEXT,
            paper_count INTEGER DEFAULT 0,
            llm_explain TEXT,
            vector_id INTEGER,
            created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS paper_authors (
            id BIGSERIAL PRIMARY KEY,
            paper_id TEXT NOT NULL REFERENCES papers(paper_id) ON DELETE CASCADE,
            scholar_id TEXT NOT NULL REFERENCES scholars(scholar_id) ON DELETE CASCADE,
            UNIQUE(paper_id, scholar_id)
        )
        """,
        f"""
        CREATE TABLE IF NOT EXISTS vec_papers (
            vector_id INTEGER PRIMARY KEY,
            embedding vector({VECTOR_DIMENSION}) NOT NULL
        )
        """,
        f"""
        CREATE TABLE IF NOT EXISTS vec_authors (
            author_id INTEGER PRIMARY KEY,
            embedding vector({VECTOR_DIMENSION}) NOT NULL
        )
        """,
        "CREATE INDEX IF NOT EXISTS idx_paper_authors_paper ON paper_authors(paper_id)",
        "CREATE INDEX IF NOT EXISTS idx_paper_authors_scholar ON paper_authors(scholar_id)",
        "CREATE INDEX IF NOT EXISTS idx_papers_vector_id ON papers(vector_id)",
        "CREATE INDEX IF NOT EXISTS idx_scholars_vector_id ON scholars(vector_id)",
        "CREATE INDEX IF NOT EXISTS idx_scholars_name ON scholars(name)",
        """
        CREATE INDEX IF NOT EXISTS idx_vec_papers_embedding_cosine
        ON vec_papers USING hnsw (embedding vector_cosine_ops)
        """,
        """
        CREATE INDEX IF NOT EXISTS idx_vec_authors_embedding_cosine
        ON vec_authors USING hnsw (embedding vector_cosine_ops)
        """,
    ]

    with conn.cursor() as cur:
        for statement in statements:
            cur.execute(statement)
    conn.commit()


def reset_schema(conn: "psycopg.Connection") -> None:
    """Drop application tables so a migration can rebuild them from scratch."""
    with conn.cursor() as cur:
        cur.execute("DROP TABLE IF EXISTS paper_authors CASCADE")
        cur.execute("DROP TABLE IF EXISTS vec_authors CASCADE")
        cur.execute("DROP TABLE IF EXISTS vec_papers CASCADE")
        cur.execute("DROP TABLE IF EXISTS scholars CASCADE")
        cur.execute("DROP TABLE IF EXISTS papers CASCADE")
    conn.commit()


def schema_smoke_check(conn: "psycopg.Connection") -> Dict[str, bool]:
    """Check that the expected pgvector schema pieces exist."""
    expected_tables = ["papers", "scholars", "paper_authors", "vec_papers", "vec_authors"]
    expected_indexes = ["idx_vec_papers_embedding_cosine", "idx_vec_authors_embedding_cosine"]

    with conn.cursor() as cur:
        cur.execute("SELECT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector')")
        extension_exists = bool(cur.fetchone()[0])

        table_checks = {}
        for table_name in expected_tables:
            cur.execute("SELECT to_regclass(%s) IS NOT NULL", (table_name,))
            table_checks[table_name] = bool(cur.fetchone()[0])

        index_checks = {}
        for index_name in expected_indexes:
            cur.execute("SELECT to_regclass(%s) IS NOT NULL", (index_name,))
            index_checks[index_name] = bool(cur.fetchone()[0])

    return {
        "extension_vector": extension_exists,
        **{f"table_{name}": ok for name, ok in table_checks.items()},
        **{f"index_{name}": ok for name, ok in index_checks.items()},
    }
