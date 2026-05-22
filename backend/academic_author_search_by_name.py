from typing import Optional

from academic_author_search import (
    MAX_SIMILAR_AUTHORS,
    RELATED_AUTHOR_PAPER_LIMIT,
    TARGET_AUTHOR_PAPER_LIMIT,
    author_search,
)
from database import db_connection


def _strip_scholar_prefix(scholar_id: str) -> str:
    if scholar_id and scholar_id.startswith("scholar_"):
        return scholar_id.replace("scholar_", "", 1)
    return scholar_id


def search_author_by_name(
    db_path: Optional[str] = None,
    author_name: str = "",
    top_k: int = MAX_SIMILAR_AUTHORS,
    target_paper_limit: int = TARGET_AUTHOR_PAPER_LIMIT,
    related_paper_limit: int = RELATED_AUTHOR_PAPER_LIMIT,
    test_mode: bool = True,
) -> dict:
    """
    Search scholars by fuzzy name match.

    Args:
        db_path: Legacy parameter; when provided it is treated as a DATABASE_URL override.
        author_name: Name fragment.
        top_k: Number of papers/similar scholars to return when a scholar is selected.
        test_mode: Whether to run an interactive test flow.
    """
    with db_connection(db_path) as db:
        search_term = f"%{author_name}%"
        with db.cursor() as cur:
            cur.execute(
                """
                SELECT scholar_id, name, department, paper_count
                FROM scholars
                WHERE name ILIKE %s
                ORDER BY paper_count DESC NULLS LAST
                """,
                (search_term,),
            )
            results = cur.fetchall()

    if not results:
        if test_mode:
            print(f"未找到名称包含 '{author_name}' 的学者")
        return {
            "results": [],
            "need_selection": False,
            "candidates": [],
        }

    if len(results) > 1:
        if test_mode:
            print(f"找到 {len(results)} 个名称包含 '{author_name}' 的学者:")
            print("=" * 80)
            for i, (scholar_id, name, dept, paper_count) in enumerate(results):
                print(f"{i + 1}. 姓名: {name}")
                print(f"   部门: {dept}")
                print(f"   论文数量: {paper_count}")
                print(f"   学者ID: {scholar_id}")
                print("-" * 80)

            while True:
                try:
                    choice = int(input("请输入序号选择学者: "))
                    if 1 <= choice <= len(results):
                        selected = results[choice - 1]
                        break
                    print(f"请输入 1 到 {len(results)} 之间的序号")
                except ValueError:
                    print("请输入有效的数字")

            scholar_id_num = _strip_scholar_prefix(selected[0])
            search_results = author_search(
                db_path=db_path,
                scholar_id=scholar_id_num,
                top_k=top_k,
                target_paper_limit=target_paper_limit,
                related_paper_limit=related_paper_limit,
                test_mode=test_mode,
            )
            return {
                "results": search_results,
                "need_selection": False,
                "candidates": [],
            }

        candidates = []
        for i, (scholar_id, name, dept, paper_count) in enumerate(results):
            candidates.append(
                {
                    "index": i + 1,
                    "scholar_id": _strip_scholar_prefix(scholar_id),
                    "name": name,
                    "department": dept,
                    "paper_count": paper_count,
                }
            )

        return {
            "results": [],
            "need_selection": True,
            "candidates": candidates,
        }

    selected = results[0]
    scholar_id_num = _strip_scholar_prefix(selected[0])
    search_results = author_search(
        db_path=db_path,
        scholar_id=scholar_id_num,
        top_k=top_k,
        target_paper_limit=target_paper_limit,
        related_paper_limit=related_paper_limit,
        test_mode=test_mode,
    )
    return {
        "results": search_results,
        "need_selection": False,
        "candidates": [],
    }


if __name__ == "__main__":
    result = search_author_by_name(author_name="zhang", top_k=10)
    if result["need_selection"]:
        print("找到多个学者，请选择：")
        for candidate in result["candidates"]:
            print(f"{candidate['index']}. 姓名: {candidate['name']}")
            print(f"   部门: {candidate['department']}")
            print(f"   论文数量: {candidate['paper_count']}")
            print(f"   学者ID: {candidate['scholar_id']}")
            print("-" * 80)
    else:
        print(f"找到 {len(result['results'])} 个相似学者")
