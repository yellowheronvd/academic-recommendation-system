from typing import List, Optional

from database import cosine_similarity_score, db_connection


def normalize_scholar_id(scholar_id: str) -> str:
    if scholar_id and not scholar_id.startswith("scholar_"):
        return f"scholar_{scholar_id}"
    return scholar_id


def resolve_scholar_to_author_int(db, scholar_id_input: str) -> Optional[int]:
    """Resolve a scholar ID to the integer ID used by vec_authors."""
    candidates = [str(scholar_id_input)]
    if not str(scholar_id_input).startswith("scholar_"):
        candidates.append(f"scholar_{scholar_id_input}")

    with db.cursor() as cur:
        for candidate in candidates:
            cur.execute(
                "SELECT vector_id FROM scholars WHERE scholar_id = %s",
                (candidate,),
            )
            row = cur.fetchone()
            if row and row[0] is not None:
                return int(row[0])

    return None


def get_author_papers(db, scholar_id: str, limit: int = 25):
    """Get papers for a scholar ordered by publish time."""
    scholar_id = normalize_scholar_id(scholar_id)

    with db.cursor() as cur:
        cur.execute(
            """
            SELECT p.paper_id, p.title, p.venue, p.keywords, p.publish_time, p.original_author
            FROM papers p
            JOIN paper_authors pa ON p.paper_id = pa.paper_id
            WHERE pa.scholar_id = %s
            ORDER BY p.publish_time DESC NULLS LAST
            LIMIT %s
            """,
            (scholar_id, limit),
        )
        return cur.fetchall()


def author_search(
    db_path: Optional[str] = None,
    scholar_id: str = None,
    top_k: int = 5,
    test_mode: bool = True,
) -> List[dict]:
    """Search for scholars similar to a given scholar using pgvector cosine distance."""
    scholar_id = normalize_scholar_id(scholar_id)

    with db_connection(db_path) as db:
        def search_similar_authors(target_scholar_id: str, limit: int = 25):
            author_int = resolve_scholar_to_author_int(db, target_scholar_id)
            if author_int is None:
                raise ValueError(f"无法找到学者 {target_scholar_id}")

            with db.cursor() as cur:
                cur.execute(
                    "SELECT embedding FROM vec_authors WHERE author_id = %s",
                    (author_int,),
                )
                row = cur.fetchone()
                if row is None or row[0] is None:
                    raise ValueError(f"学者 {target_scholar_id} ({author_int}) 在 vec_authors 中没有 embedding")

                query_embedding = row[0]
                cur.execute(
                    """
                    WITH nearest AS (
                        SELECT
                            author_id,
                            embedding <=> %s AS distance
                        FROM vec_authors
                        ORDER BY embedding <=> %s
                        LIMIT %s
                    )
                    SELECT
                        s.scholar_id,
                        s.name,
                        s.department,
                        s.paper_count,
                        s.llm_explain,
                        n.distance
                    FROM nearest n
                    LEFT JOIN scholars s ON s.vector_id = n.author_id
                    ORDER BY n.distance
                    """,
                    (query_embedding, query_embedding, limit),
                )
                return cur.fetchall()

        search_results = search_similar_authors(scholar_id, limit=top_k)

        formatted_authors = []
        for i, row in enumerate(search_results):
            scholar_id_result, name, department, paper_count, llm_explain, distance = row
            if not scholar_id_result:
                continue

            formatted_author = {
                "name": name,
                "department": department,
                "id": scholar_id_result.split("_")[-1],
                "total_paper_count": paper_count,
                "paper_count_in_results": paper_count,
                "llm_explain": llm_explain,
                "search_score": round(cosine_similarity_score(distance), 4),
                "related_papers": [],
            }

            if i == 0:
                papers = get_author_papers(db, scholar_id_result)
                formatted_author["related_papers"] = [
                    {
                        "title": paper[1],
                        "venue": paper[2],
                        "keywords": paper[3],
                        "publish_time": paper[4],
                        "similarity_score": 1.0,
                        "authors": paper[5],
                    }
                    for paper in papers
                ]

            formatted_authors.append(formatted_author)

        if test_mode:
            print(f"\n与学者 {scholar_id} 相似的学者搜索结果")
            print("=" * 80)
            for i, author in enumerate(formatted_authors):
                print(f"{i + 1}. 学者ID: {author['id']}")
                print(f"   姓名: {author['name']}")
                print(f"   部门: {author['department']}")
                print(f"   论文数量: {author['total_paper_count']}")
                print(f"   LLM 概括: {author['llm_explain']}")
                print(f"   搜索分数: {author['search_score']}")
                print("-" * 80)

        return formatted_authors


if __name__ == "__main__":
    results = author_search(scholar_id="2212005", top_k=10)
    print(type(results))
    print(f"找到 {len(results)} 个相似学者")
