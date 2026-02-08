import sqlite3
import sqlite_vec
import struct
from typing import List, Tuple, Dict
from datetime import datetime
from collections import defaultdict
import json


def serialize_f32(vector: List[float]) -> bytes:
    """serializes a list of floats into a compact "raw bytes" format"""
    return struct.pack("%sf" % len(vector), *vector)

def author_rerank(
    db_path: str,
    paper_results: List[Tuple],
    time_weight: float = 0.3,
    relevance_weight: float = 0.5,
    count_weight: float = 0.2,
) -> List[Dict]:
    """
    详细版作者重排，从数据库中获取作者详细信息
    
    Args:
        db_path: SQLite 数据库路径
        paper_results: paper_search 返回的结果列表
        time_weight: 时效性权重
        relevance_weight: 相关性权重
        count_weight: 论文数量权重
    
    Returns:
        重排后的作者列表，包含详细的评分信息
    """
    db = sqlite3.connect(db_path)
    db.enable_load_extension(True)
    sqlite_vec.load(db)
    db.enable_load_extension(False)
    
    try:
        author_papers = defaultdict(list)
        author_ids = set()
        
        for paper in paper_results:
            paper_id, title, keywords, publish_time, venue, authors, distance = paper
            
            if authors:
                author_list = [a.strip() for a in authors.split(';') if a.strip()]
                
                for author_name in author_list:
                    author_papers[author_name].append({
                        'paper_id': paper_id,
                        'title': title,
                        'keywords': keywords,
                        'publish_time': publish_time,
                        'venue': venue,
                        'distance': distance
                    })
                    
                    author_ids.add(author_name)
        
        author_info_map = {}
        for author_name in author_ids:
            rows = db.execute(
                "SELECT scholar_id, name, department, paper_count, llm_explain FROM scholars WHERE name = ?",
                (author_name,)
            ).fetchall()
            
            if rows:
                row = rows[0]
                author_info_map[author_name] = {
                    'scholar_id': row[0],
                    'name': row[1],
                    'department': row[2],
                    'paper_count': row[3],
                    'llm_explain': row[4]
                }
            else:
                author_info_map[author_name] = {
                    'scholar_id': None,
                    'name': author_name,
                    'department': None,
                    'paper_count': None,
                    'llm_explain': None
                }
        
        current_year = datetime.now().year
        author_scores = {}
        
        for author_name, papers in author_papers.items():
            paper_count = len(papers)
            
            if paper_count == 0:
                continue
            
            relevance_scores = []
            time_scores = []
            
            for paper in papers:
                distance = paper['distance']
                relevance_score = 1 / (1 + distance)
                relevance_scores.append(relevance_score)
                
                publish_time = paper['publish_time']
                if publish_time:
                    try:
                        if isinstance(publish_time, str):
                            publish_time = int(publish_time[:4])
                        else:
                            publish_time = int(publish_time)
                        
                        years_diff = current_year - publish_time
                        time_score = max(0, 1 - years_diff / 10)
                    except (ValueError, TypeError):
                        time_score = 0.5
                else:
                    time_score = 0.5
                
                time_scores.append(time_score)
            
            avg_relevance = sum(relevance_scores) / len(relevance_scores)
            avg_time = sum(time_scores) / len(time_scores)
            
            author_info = author_info_map[author_name]
            total_paper_count = author_info['paper_count'] if author_info['paper_count'] else paper_count
            count_score = min(1, paper_count / 10)
            
            final_score = (
                time_weight * avg_time +
                relevance_weight * avg_relevance +
                count_weight * count_score
            )
            
            author_scores[author_name] = {
                'scholar_id': author_info['scholar_id'],
                'name': author_name,
                'department': author_info['department'],
                'total_paper_count': total_paper_count,
                'llm_explain': author_info['llm_explain'],
                'score': final_score,
                'paper_count': paper_count,
                'avg_relevance': avg_relevance,
                'avg_time_score': avg_time,
                'count_score': count_score,
                'papers': sorted(papers, key=lambda x: x['distance'])
            }
        
        sorted_authors = sorted(author_scores.values(), key=lambda x: x['score'], reverse=True)
        
        # 转换为前端友好的格式
        formatted_authors = []
        for author in sorted_authors:
            formatted_author = {
                "name": author['name'],
                "department": author['department'],
                "id": author['scholar_id'],
                "total_paper_count": author['total_paper_count'],
                "paper_count_in_results": author['paper_count'],
                "llm_explain": author['llm_explain'],
                "search_score": round(author['score'], 4),
                "related_papers": [
                    {
                        "title": paper['title'],
                        "venue": paper['venue'],
                        "keywords": paper['keywords'],
                        "publish_time": paper['publish_time'],
                        "similarity_score": round(1 / (1 + paper['distance']), 4)
                    }
                    for paper in author['papers']
                ]
            }
            formatted_authors.append(formatted_author)
        
        return formatted_authors
        
    finally:
        db.close()


def convert_to_frontend_format(authors_data: List[Dict]) -> str:
    """
    将重排结果转换为JSON格式，便于前端展示
    
    Args:
        authors_data: 作者重排结果列表
    
    Returns:
        JSON字符串格式的数据
    """
    frontend_data = {
        "status": "success",
        "data": {
            "authors": authors_data
        },
        "total_count": len(authors_data)
    }
    
    return json.dumps(frontend_data, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    from academic_paper_search import paper_search
    import time
    db_path = r"D:\hjf\academic-recommendation-system\backend\data\papers.db"
    time1 = time.time()
    search_results = paper_search(query="基于多维特征的引文扩散模式预测研究", top_k=20, test_mode=False)
    time2 = time.time()
    print(f"搜索到 {len(search_results)} 篇论文")
    
    reranked_authors = author_rerank(
        db_path,
        search_results,
        time_weight=0.3,
        relevance_weight=0.5,
        count_weight=0.2,
    )
    time3 = time.time()
    print(f"检索耗时: {time2 - time1:.4f} 秒")
    print(f"重排耗时: {time3 - time2:.4f} 秒")

    print(f"\n重排后共 {len(reranked_authors)} 位作者")
    
    # 输出前端格式的JSON数据
    json_output = convert_to_frontend_format(reranked_authors)
    print("\n前端可用的JSON格式数据:")
    print(json_output)