from collections import defaultdict
from datetime import datetime
from http import HTTPStatus
from typing import Dict, List, Optional, Tuple
import json
import math
import os

import dashscope
from dotenv import load_dotenv

from database import cosine_similarity_score, db_connection


load_dotenv()
api_key = os.getenv("rerank_API_KEY")


def author_rerank(
    db_path: Optional[str] = None,
    paper_results: List[Tuple] = None,
    original_query: str = None,
) -> List[Dict]:
    """
    Rerank authors based on paper search results and scholar metadata.

    Args:
        db_path: Legacy parameter; when provided it is treated as a DATABASE_URL override.
        paper_results: Results returned by paper_search.
        original_query: Original user query for text rerank.
    """
    paper_results = paper_results or []

    rerank_scores = {}
    if original_query and paper_results:
        try:
            documents = [
                f"{paper[1] or ''} {paper[2] or ''}".strip()
                for paper in paper_results
            ]
            resp = dashscope.TextReRank.call(
                model="qwen3-rerank",
                api_key=api_key,
                query=original_query,
                documents=documents,
                return_documents=True,
                instruct="Given a web search query, retrieve relevant passages that answer the query.",
            )
            if resp.status_code == HTTPStatus.OK:
                for result in resp.output.results:
                    rerank_scores[result.index] = result.relevance_score
            else:
                print(f"Rerank API error: {resp}")
        except Exception as e:
            print(f"Rerank API exception: {e}")

    with db_connection(db_path) as db:
        author_papers = defaultdict(list)
        author_ids = set()

        for paper_idx, paper in enumerate(paper_results):
            paper_id, title, keywords, publish_time, venue, original_authors, authors, distance = paper

            if authors:
                author_list = [a.strip() for a in authors.split(";") if a.strip()]
                for author_name in author_list:
                    author_papers[author_name].append(
                        {
                            "paper_id": paper_id,
                            "title": title,
                            "keywords": keywords,
                            "publish_time": publish_time,
                            "venue": venue,
                            "original_authors": original_authors,
                            "authors": authors,
                            "distance": distance,
                            "paper_index": paper_idx,
                        }
                    )
                    author_ids.add(author_name)

        author_info_map = {}
        with db.cursor() as cur:
            for author_name in author_ids:
                cur.execute(
                    """
                    SELECT scholar_id, name, department, paper_count, llm_explain
                    FROM scholars
                    WHERE name = %s
                    """,
                    (author_name,),
                )
                rows = cur.fetchall()

                if rows:
                    row = rows[0]
                    author_info_map[author_name] = {
                        "scholar_id": row[0],
                        "name": row[1],
                        "department": row[2],
                        "paper_count": row[3],
                        "llm_explain": row[4],
                    }
                else:
                    author_info_map[author_name] = {
                        "scholar_id": None,
                        "name": author_name,
                        "department": None,
                        "paper_count": None,
                        "llm_explain": None,
                    }

        current_year = datetime.now().year
        author_scores = {}

        for author_name, papers in author_papers.items():
            paper_count = len(papers)
            if paper_count == 0:
                continue

            base_scores = []
            time_scores = []

            for paper in papers:
                paper_index = paper["paper_index"]
                if paper_index in rerank_scores:
                    relevance_score = rerank_scores[paper_index]
                else:
                    relevance_score = cosine_similarity_score(paper["distance"])

                publish_time = paper["publish_time"]
                if publish_time:
                    try:
                        if isinstance(publish_time, str):
                            publish_time = int(publish_time[:4])
                        else:
                            publish_time = int(publish_time)

                        years_diff = current_year - publish_time
                        time_decay = math.exp(-0.1 * years_diff)
                    except (ValueError, TypeError):
                        time_decay = 0.5
                else:
                    time_decay = 0.5

                base_score = relevance_score * time_decay
                base_scores.append(base_score)
                time_scores.append(time_decay)

            weighted_base_scores = []
            for base_score in base_scores:
                if base_score < 0.4:
                    weighted_base_scores.append(base_score * 0.5)
                elif base_score < 0.6:
                    weighted_base_scores.append(base_score)
                else:
                    weighted_base_scores.append(base_score * 1.2)

            total_weighted_base = sum(weighted_base_scores)
            max_base_score = max(base_scores) if base_scores else 0
            quality_factor = 0.5 + 0.5 * max_base_score if base_scores else 0

            if paper_count > 0:
                base_quantity_factor = math.log(paper_count + 1) / math.log(10)
                avg_base_score = sum(base_scores) / len(base_scores)
                if avg_base_score < 0.4:
                    quantity_factor = base_quantity_factor * 0.5
                elif avg_base_score < 0.6:
                    quantity_factor = base_quantity_factor
                else:
                    quantity_factor = base_quantity_factor * 1.2
                quantity_factor = min(quantity_factor, 1.0)
            else:
                quantity_factor = 0

            final_score = total_weighted_base * quality_factor * quantity_factor
            avg_relevance = sum(base_scores) / len(base_scores) if base_scores else 0
            avg_time = sum(time_scores) / len(time_scores) if time_scores else 0

            author_info = author_info_map[author_name]
            total_paper_count = author_info["paper_count"] if author_info["paper_count"] else paper_count

            author_scores[author_name] = {
                "scholar_id": author_info["scholar_id"],
                "name": author_name,
                "department": author_info["department"],
                "total_paper_count": total_paper_count,
                "llm_explain": author_info["llm_explain"],
                "score": final_score,
                "paper_count": paper_count,
                "avg_relevance": avg_relevance,
                "avg_time_score": avg_time,
                "quantity_factor": quantity_factor,
                "papers": sorted(papers, key=lambda x: x["distance"]),
            }

        sorted_authors = sorted(author_scores.values(), key=lambda x: x["score"], reverse=True)

        formatted_authors = []
        for author in sorted_authors:
            scholar_id = author["scholar_id"] or ""
            formatted_author = {
                "name": author["name"],
                "department": author["department"],
                "id": scholar_id.split("_")[-1] if scholar_id else "",
                "total_paper_count": author["total_paper_count"],
                "paper_count_in_results": author["paper_count"],
                "llm_explain": author["llm_explain"],
                "search_score": round(author["score"], 4),
                "related_papers": [
                    {
                        "title": paper["title"],
                        "venue": paper["venue"],
                        "keywords": paper["keywords"],
                        "publish_time": paper["publish_time"],
                        "similarity_score": round(cosine_similarity_score(paper["distance"]), 4),
                        "authors": paper.get("original_authors", paper.get("authors", "")),
                    }
                    for paper in author["papers"]
                ],
            }
            formatted_authors.append(formatted_author)

        return formatted_authors


def convert_to_frontend_format(authors_data: List[Dict]) -> str:
    """Convert reranked authors to JSON for frontend display."""
    frontend_data = {
        "status": "success",
        "data": {
            "authors": authors_data,
        },
        "total_count": len(authors_data),
    }
    return json.dumps(frontend_data, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    from academic_paper_search import paper_search

    original_query = "基于多维特征的引文扩散模式预测研究"
    time1 = datetime.now()
    query_expanded, search_results = paper_search(query=original_query, top_k=20, test_mode=False)
    time2 = datetime.now()
    print(f"搜索到 {len(search_results)} 篇论文")

    reranked_authors = author_rerank(
        paper_results=search_results,
        original_query=original_query,
    )
    time3 = datetime.now()
    print(f"检索耗时: {(time2 - time1).total_seconds():.4f} 秒")
    print(f"重排耗时: {(time3 - time2).total_seconds():.4f} 秒")
    print(f"\n重排后共 {len(reranked_authors)} 位作者")
    print(convert_to_frontend_format(reranked_authors))
