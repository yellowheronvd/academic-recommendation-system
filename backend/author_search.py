from typing import Dict, Optional

from database import db_connection


def normalize_scholar_id(scholar_id: str) -> str:
    if scholar_id and not scholar_id.startswith("scholar_"):
        return f"scholar_{scholar_id}"
    return scholar_id


def get_author_info(db, scholar_id: str) -> Optional[Dict]:
    """Get basic scholar information."""
    scholar_id = normalize_scholar_id(scholar_id)

    with db.cursor() as cur:
        cur.execute(
            """
            SELECT scholar_id, name, department, paper_count, llm_explain
            FROM scholars
            WHERE scholar_id = %s
            """,
            (scholar_id,),
        )
        row = cur.fetchone()

    if not row:
        return None

    scholar_id_result, name, department, paper_count, llm_explain = row
    return {
        "name": name,
        "department": department,
        "id": scholar_id_result.split("_")[-1],
        "total_paper_count": paper_count,
        "llm_explain": llm_explain,
    }


def get_author_papers(db, scholar_id: str, limit: int = 10):
    """Get the latest papers for a scholar."""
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
    top_k: int = 10,
) -> Dict:
    """
    Scholar information search.

    Args:
        db_path: Legacy parameter; when provided it is treated as a DATABASE_URL override.
        scholar_id: Scholar ID.
        top_k: Number of latest papers to return.
    """
    with db_connection(db_path) as db:
        author_info = get_author_info(db, scholar_id)
        if not author_info:
            return {"error": f"学者 {scholar_id} 未找到"}

        papers = get_author_papers(db, scholar_id, limit=top_k)
        formatted_papers = [
            {
                "title": paper[1],
                "venue": paper[2],
                "keywords": paper[3],
                "publish_time": paper[4],
                "authors": paper[5],
            }
            for paper in papers
        ]

        return {
            "scholar": author_info,
            "latest_papers": formatted_papers,
            "paper_count": len(formatted_papers),
        }


if __name__ == "__main__":
    result = author_search(scholar_id="2212005")
    if "error" in result:
        print(result["error"])
    else:
        print("学者信息:")
        print(f"姓名: {result['scholar']['name']}")
        print(f"部门: {result['scholar']['department']}")
        print(f"ID: {result['scholar']['id']}")
        print(f"论文总数: {result['scholar']['total_paper_count']}")
        print(f"研究领域: {result['scholar']['llm_explain']}")
        print(f"\n最新 {result['paper_count']} 篇论文:")
        for i, paper in enumerate(result["latest_papers"]):
            print(f"{i + 1}. {paper['title']}")
            print(f"   期刊: {paper['venue']}")
            print(f"   发表时间: {paper['publish_time']}")
            print(f"   作者: {paper['authors']}")
            print()
