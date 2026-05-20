from typing import Iterable, Optional

import numpy as np

from database import db_connection, initialize_schema


def _to_float32_array(vector_value) -> np.ndarray:
    return np.array(list(vector_value), dtype=np.float32)


def _chunks(items: Iterable, size: int):
    batch = []
    for item in items:
        batch.append(item)
        if len(batch) >= size:
            yield batch
            batch = []
    if batch:
        yield batch


def build_author_vectors(database_url: Optional[str] = None, batch_size: int = 1000):
    """Rebuild vec_authors by averaging every scholar's paper vectors."""
    with db_connection(database_url) as db:
        initialize_schema(db)

        with db.cursor() as cur:
            cur.execute(
                """
                SELECT s.vector_id, vp.embedding
                FROM vec_papers vp
                LEFT JOIN papers p ON p.vector_id = vp.vector_id
                LEFT JOIN paper_authors pa ON p.paper_id = pa.paper_id
                LEFT JOIN scholars s ON s.scholar_id = pa.scholar_id
                WHERE s.vector_id IS NOT NULL AND vp.embedding IS NOT NULL
                """
            )

            sums = {}
            counts = {}
            processed = 0

            for vector_id, embedding in cur:
                vec = _to_float32_array(embedding)
                if vector_id in sums:
                    sums[vector_id] += vec
                    counts[vector_id] += 1
                else:
                    sums[vector_id] = vec.copy()
                    counts[vector_id] = 1

                processed += 1
                if processed % 10000 == 0:
                    print(f"已处理 {processed} 条论文-作者关系记录")

        print(f"共收集到 {len(sums)} 位不同作者的信息")

        params = (
            (vector_id, (total / counts[vector_id]).astype(np.float32).tolist())
            for vector_id, total in sums.items()
        )

        inserted_updated_count = 0
        with db.cursor() as cur:
            for batch in _chunks(params, batch_size):
                cur.executemany(
                    """
                    INSERT INTO vec_authors (author_id, embedding)
                    VALUES (%s, %s)
                    ON CONFLICT (author_id) DO UPDATE SET
                        embedding = EXCLUDED.embedding
                    """,
                    batch,
                )
                inserted_updated_count += len(batch)
                db.commit()
                print(f"已插入/更新 {inserted_updated_count} 位作者的向量")

    print(f"成功插入/更新 {inserted_updated_count} 位作者的向量到 vec_authors 表")


if __name__ == "__main__":
    build_author_vectors()
    print("作者向量构建完成！")
