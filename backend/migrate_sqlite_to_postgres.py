import argparse
import sqlite3
from pathlib import Path
from typing import Callable, Sequence

from database import (
    VECTOR_DIMENSION,
    db_connection,
    initialize_schema,
    reset_schema,
    schema_smoke_check,
)


DEFAULT_SQLITE_PATH = Path(__file__).resolve().parent / "data" / "papers.db"


def open_sqlite_readonly(sqlite_path: Path) -> sqlite3.Connection:
    try:
        import sqlite_vec
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "sqlite-vec is required to read the old SQLite vector tables. "
            "Run: pip install -r requirements.txt"
        ) from exc

    conn = sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True)
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    return conn


def deserialize_f32(blob) -> list:
    import numpy as np

    vector = np.frombuffer(bytes(blob), dtype=np.float32)
    if vector.size != VECTOR_DIMENSION:
        raise ValueError(f"Expected vector({VECTOR_DIMENSION}), got vector({vector.size})")
    return vector.tolist()


def migrate_batches(
    sqlite_cur: sqlite3.Cursor,
    pg_conn,
    select_sql: str,
    upsert_sql: str,
    label: str,
    batch_size: int,
    transform: Callable[[Sequence], Sequence] = lambda row: row,
) -> int:
    sqlite_cur.execute(select_sql)
    migrated = 0

    with pg_conn.cursor() as pg_cur:
        while True:
            rows = sqlite_cur.fetchmany(batch_size)
            if not rows:
                break

            params = [transform(row) for row in rows]
            pg_cur.executemany(upsert_sql, params)
            pg_conn.commit()

            migrated += len(rows)
            print(f"{label}: migrated {migrated}")

    return migrated


def table_count(conn, table_name: str) -> int:
    cur = conn.execute(f"SELECT COUNT(*) FROM {table_name}")
    return int(cur.fetchone()[0])


def postgres_count(pg_conn, table_name: str) -> int:
    with pg_conn.cursor() as cur:
        cur.execute(f"SELECT COUNT(*) FROM {table_name}")
        return int(cur.fetchone()[0])


def verify_counts(sqlite_conn: sqlite3.Connection, pg_conn) -> None:
    expected = {
        "papers": table_count(sqlite_conn, "papers"),
        "scholars": table_count(sqlite_conn, "scholars"),
        "paper_authors": table_count(sqlite_conn, "paper_authors"),
        "vec_papers": table_count(sqlite_conn, "vec_papers"),
        "vec_authors": table_count(sqlite_conn, "vec_authors"),
    }

    print("\nMigration row count verification:")
    for table_name, expected_count in expected.items():
        actual_count = postgres_count(pg_conn, table_name)
        status = "ok" if expected_count == actual_count else "mismatch"
        print(f"{table_name}: sqlite={expected_count}, postgres={actual_count} [{status}]")


def migrate(sqlite_path: Path, reset: bool, batch_size: int, database_url: str = None) -> None:
    if not sqlite_path.exists():
        raise FileNotFoundError(f"SQLite database not found: {sqlite_path}")

    sqlite_conn = open_sqlite_readonly(sqlite_path)
    sqlite_cur = sqlite_conn.cursor()

    with db_connection(database_url) as pg_conn:
        if reset:
            print("Resetting PostgreSQL schema...")
            reset_schema(pg_conn)

        initialize_schema(pg_conn)
        checks = schema_smoke_check(pg_conn)
        missing = [name for name, ok in checks.items() if not ok]
        if missing:
            raise RuntimeError(f"PostgreSQL schema smoke check failed: {missing}")

        migrate_batches(
            sqlite_cur,
            pg_conn,
            """
            SELECT paper_id, title, keywords, publish_time, venue, vector_id, created_at, original_author
            FROM papers
            ORDER BY paper_id
            """,
            """
            INSERT INTO papers (
                paper_id, title, keywords, publish_time, venue, vector_id, created_at, original_author
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (paper_id) DO UPDATE SET
                title = EXCLUDED.title,
                keywords = EXCLUDED.keywords,
                publish_time = EXCLUDED.publish_time,
                venue = EXCLUDED.venue,
                vector_id = EXCLUDED.vector_id,
                created_at = EXCLUDED.created_at,
                original_author = EXCLUDED.original_author
            """,
            "papers",
            batch_size,
        )

        migrate_batches(
            sqlite_cur,
            pg_conn,
            """
            SELECT scholar_id, name, department, paper_count, llm_explain, vector_id, created_at
            FROM scholars
            ORDER BY scholar_id
            """,
            """
            INSERT INTO scholars (
                scholar_id, name, department, paper_count, llm_explain, vector_id, created_at
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (scholar_id) DO UPDATE SET
                name = EXCLUDED.name,
                department = EXCLUDED.department,
                paper_count = EXCLUDED.paper_count,
                llm_explain = EXCLUDED.llm_explain,
                vector_id = EXCLUDED.vector_id,
                created_at = EXCLUDED.created_at
            """,
            "scholars",
            batch_size,
        )

        migrate_batches(
            sqlite_cur,
            pg_conn,
            """
            SELECT paper_id, scholar_id
            FROM paper_authors
            ORDER BY id
            """,
            """
            INSERT INTO paper_authors (paper_id, scholar_id)
            VALUES (%s, %s)
            ON CONFLICT (paper_id, scholar_id) DO NOTHING
            """,
            "paper_authors",
            batch_size,
        )

        migrate_batches(
            sqlite_cur,
            pg_conn,
            """
            SELECT vector_id, embedding
            FROM vec_papers
            ORDER BY vector_id
            """,
            """
            INSERT INTO vec_papers (vector_id, embedding)
            VALUES (%s, %s)
            ON CONFLICT (vector_id) DO UPDATE SET
                embedding = EXCLUDED.embedding
            """,
            "vec_papers",
            batch_size,
            transform=lambda row: (row[0], deserialize_f32(row[1])),
        )

        migrate_batches(
            sqlite_cur,
            pg_conn,
            """
            SELECT author_id, embedding
            FROM vec_authors
            ORDER BY author_id
            """,
            """
            INSERT INTO vec_authors (author_id, embedding)
            VALUES (%s, %s)
            ON CONFLICT (author_id) DO UPDATE SET
                embedding = EXCLUDED.embedding
            """,
            "vec_authors",
            batch_size,
            transform=lambda row: (row[0], deserialize_f32(row[1])),
        )

        verify_counts(sqlite_conn, pg_conn)

    sqlite_conn.close()
    print("\nMigration completed.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Migrate SQLite/sqlite-vec data to PostgreSQL/pgvector.")
    parser.add_argument("--sqlite", type=Path, default=DEFAULT_SQLITE_PATH, help="Path to the source SQLite database.")
    parser.add_argument(
        "--database-url",
        help="PostgreSQL connection string. Overrides DATABASE_URL from .env/environment.",
    )
    parser.add_argument("--reset", action="store_true", help="Drop PostgreSQL application tables before migrating.")
    parser.add_argument("--batch-size", type=int, default=1000, help="Rows to migrate per batch.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    migrate(args.sqlite, reset=args.reset, batch_size=args.batch_size, database_url=args.database_url)


if __name__ == "__main__":
    main()
