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
DEFAULT_MAX_AUTHORS = 100


def normalize_rerank_scores(rerank_scores: Dict[int, float]) -> Dict[int, float]:
    """Normalize rerank scores to a comparable 0-1 relevance scale."""
    if not rerank_scores:
        return {}

    values = [float(score) for score in rerank_scores.values()]
    min_score = min(values)
    max_score = max(values)

    if 0 <= min_score and max_score <= 1:
        return {
            index: max(0.0, min(1.0, float(score)))
            for index, score in rerank_scores.items()
        }

    if math.isclose(max_score, min_score):
        return {index: 1.0 for index in rerank_scores}

    return {
        index: max(0.0, min(1.0, (float(score) - min_score) / (max_score - min_score)))
        for index, score in rerank_scores.items()
    }


def compute_freshness_score(publish_time, current_year: int) -> float:
    """Return a bounded freshness score so older but classic papers are not erased."""
    if not publish_time:
        return 0.85

    try:
        if isinstance(publish_time, str):
            publish_year = int(publish_time[:4])
        else:
            publish_year = int(publish_time)
    except (ValueError, TypeError):
        return 0.85

    years_diff = max(0, current_year - publish_year)
    return 0.75 + 0.25 * math.exp(-0.08 * years_diff)


def compute_author_score(base_scores: List[float]) -> Dict:
    """Score an author by strongest papers first, with only mild quantity bonus."""
    if not base_scores:
        return {
            "score": 0,
            "top1_score": 0,
            "top3_score": 0,
            "evidence_score": 0,
            "quantity_bonus": 1,
            "good_paper_count": 0,
        }

    scores = sorted(base_scores, reverse=True)
    scores = [score if score >= 0.25 else score * 0.3 for score in scores]

    top1_score = scores[0]
    top3_score = sum(scores[:3]) / min(3, len(scores))
    evidence_raw = sum(
        score / math.log2(rank + 2)
        for rank, score in enumerate(scores[:5])
    )
    evidence_score = min(evidence_raw / 2.5, 1.0)
    good_paper_count = sum(1 for score in scores if score >= 0.45)
    quantity_bonus = 1 + 0.25 * (1 - math.exp(-good_paper_count / 2))

    quality_score = (
        0.55 * top1_score +
        0.30 * top3_score +
        0.15 * evidence_score
    )
    final_score = quality_score * quantity_bonus

    return {
        "score": final_score,
        "top1_score": top1_score,
        "top3_score": top3_score,
        "evidence_score": evidence_score,
        "quantity_bonus": quantity_bonus,
        "good_paper_count": good_paper_count,
    }


def author_rerank(
    db_path: Optional[str] = None,
    paper_results: List[Tuple] = None,
    original_query: str = None,
    max_authors: Optional[int] = DEFAULT_MAX_AUTHORS,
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

    normalized_rerank_scores = normalize_rerank_scores(rerank_scores)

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
                if paper_index in normalized_rerank_scores:
                    relevance_score = normalized_rerank_scores[paper_index]
                else:
                    relevance_score = cosine_similarity_score(paper["distance"])

                time_decay = compute_freshness_score(paper["publish_time"], current_year)

                base_score = relevance_score * time_decay
                paper["relevance_score"] = relevance_score
                paper["freshness_score"] = time_decay
                paper["paper_score"] = base_score
                base_scores.append(base_score)
                time_scores.append(time_decay)

            score_detail = compute_author_score(base_scores)
            final_score = score_detail["score"]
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
                "good_paper_count": score_detail["good_paper_count"],
                "top1_score": score_detail["top1_score"],
                "top3_score": score_detail["top3_score"],
                "evidence_score": score_detail["evidence_score"],
                "quantity_bonus": score_detail["quantity_bonus"],
                "avg_relevance": avg_relevance,
                "avg_time_score": avg_time,
                "papers": sorted(papers, key=lambda x: x.get("paper_score", 0), reverse=True),
            }

        sorted_authors = sorted(author_scores.values(), key=lambda x: x["score"], reverse=True)
        if max_authors is not None:
            sorted_authors = sorted_authors[:max(0, int(max_authors))]

        formatted_authors = []
        for author in sorted_authors:
            scholar_id = author["scholar_id"]
            formatted_author = {
                "name": author["name"],
                "department": author["department"],
                "id": scholar_id.split("_")[-1] if scholar_id else None,
                "total_paper_count": author["total_paper_count"],
                "paper_count_in_results": author["paper_count"],
                "llm_explain": author["llm_explain"],
                "search_score": round(author["score"], 4),
                "good_paper_count": author["good_paper_count"],
                "top1_score": round(author["top1_score"], 4),
                "top3_score": round(author["top3_score"], 4),
                "evidence_score": round(author["evidence_score"], 4),
                "quantity_bonus": round(author["quantity_bonus"], 4),
                "avg_relevance": round(author["avg_relevance"], 4),
                "avg_time_score": round(author["avg_time_score"], 4),
                "related_papers": [
                    {
                        "title": paper["title"],
                        "venue": paper["venue"],
                        "keywords": paper["keywords"],
                        "publish_time": paper["publish_time"],
                        "similarity_score": round(paper.get("relevance_score", 0), 4),
                        "paper_score": round(paper.get("paper_score", 0), 4),
                        "relevance_score": round(paper.get("relevance_score", 0), 4),
                        "freshness_score": round(paper.get("freshness_score", 0), 4),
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
