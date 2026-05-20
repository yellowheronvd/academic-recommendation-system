import time
from typing import List, Optional, Tuple

from database import db_connection, to_pgvector
from embedding import get_embedding
from query_expand import query_expand


def _search_papers(db, query_vector: List[float], top_k: int) -> List[Tuple]:
    """Search papers and return the legacy academic_paper_search tuple shape."""
    query_vector = to_pgvector(query_vector)
    with db.cursor() as cur:
        cur.execute(
            """
            WITH nearest AS (
                SELECT
                    vector_id,
                    embedding <=> %s AS distance
                FROM vec_papers
                ORDER BY embedding <=> %s
                LIMIT %s
            )
            SELECT
                p.paper_id,
                p.title,
                p.keywords,
                p.publish_time,
                p.venue,
                p.original_author,
                string_agg(s.name, '; ' ORDER BY s.name) AS authors,
                n.distance
            FROM nearest n
            LEFT JOIN papers p ON p.vector_id = n.vector_id
            LEFT JOIN paper_authors pa ON p.paper_id = pa.paper_id
            LEFT JOIN scholars s ON pa.scholar_id = s.scholar_id
            GROUP BY
                p.paper_id,
                p.title,
                p.keywords,
                p.publish_time,
                p.venue,
                p.original_author,
                n.distance
            ORDER BY n.distance
            """,
            (query_vector, query_vector, top_k),
        )
        return cur.fetchall()


def paper_search(
    db_path: Optional[str] = None,
    query: str = None,
    top_k: int = 100,
    test_mode: bool = True,
) -> List[Tuple]:
    """
    Optimized academic paper search.

    Args:
        db_path: Legacy parameter; when provided it is treated as a DATABASE_URL override.
        query: User query.
        top_k: Number of results to return.
        test_mode: Whether to print test output.
    """
    with db_connection(db_path) as db:
        start_time = time.time()

        query_expanded = query_expand(query)
        query_vector = get_embedding([query_expanded])[query_expanded]
        if query_vector is None:
            query_vector = [0.5] * 1024
            print("传入向量为空，此时使用的是默认测试查询向量")

        search_results = _search_papers(db, query_vector, top_k)
        end_time = time.time()
        print(f"查询耗时: {end_time - start_time:.4f} 秒")

        if test_mode:
            print("\nSearch results with paper details:")
            print("=" * 80)
            for row in search_results:
                paper_id, title, keywords, publish_time, venue, original_authors, authors, distance = row
                print(f"Paper ID: {paper_id}")
                print(f"Title: {title}")
                print(f"Keywords: {keywords}")
                print(f"Publish Time: {publish_time}")
                print(f"Venue: {venue}")
                print(f"Original Authors: {original_authors}")
                print(f"Authors: {authors}")
                print(f"Distance: {distance:.6f}")
                print("-" * 80)

        return query_expanded, search_results


if __name__ == "__main__":
    expanded, results = paper_search(query="引文", top_k=10, test_mode=False)
    print(f"扩展查询: {expanded}")
    print(f"结果类型: {type(results)}")
    print(f"结果数量: {len(results)}")
