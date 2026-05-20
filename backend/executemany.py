from pathlib import Path

import numpy as np

from database import db_connection, initialize_schema


DEFAULT_VECTORS_FILE = Path(r"D:\hjf\academic-recommendation-system\embedded_data\all_vectors.npy")


def load_paper_vectors_from_npy(vectors_file: Path = DEFAULT_VECTORS_FILE, batch_size: int = 1000) -> None:
    """Load paper vectors from a .npy file into PostgreSQL/pgvector."""
    all_vectors = np.load(vectors_file)

    with db_connection() as conn:
        initialize_schema(conn)
        with conn.cursor() as cur:
            for start in range(0, len(all_vectors), batch_size):
                batch = [
                    (idx, all_vectors[idx].astype(np.float32).tolist())
                    for idx in range(start, min(start + batch_size, len(all_vectors)))
                ]
                cur.executemany(
                    """
                    INSERT INTO vec_papers (vector_id, embedding)
                    VALUES (%s, %s)
                    ON CONFLICT (vector_id) DO UPDATE SET
                        embedding = EXCLUDED.embedding
                    """,
                    batch,
                )
                conn.commit()
                print(f"Loaded {start + len(batch)}/{len(all_vectors)} paper vectors")

    print("All vector upserts completed successfully.")


if __name__ == "__main__":
    load_paper_vectors_from_npy()
