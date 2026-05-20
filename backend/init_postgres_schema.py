import argparse

from database import db_connection, initialize_schema, schema_smoke_check


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Initialize PostgreSQL/pgvector schema.")
    parser.add_argument(
        "--database-url",
        help="PostgreSQL connection string. Overrides DATABASE_URL from .env/environment.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with db_connection(args.database_url) as conn:
        initialize_schema(conn)
        checks = schema_smoke_check(conn)

    print("PostgreSQL schema initialized.")
    for name, ok in checks.items():
        print(f"{name}: {'ok' if ok else 'missing'}")


if __name__ == "__main__":
    main()
