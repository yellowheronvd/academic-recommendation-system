import sqlite3
import sqlite_vec
import struct
from typing import List, Tuple, Dict
from datetime import datetime
from collections import defaultdict


def serialize_f32(vector: List[float]) -> bytes:
    """serializes a list of floats into a compact "raw bytes" format"""
    return struct.pack("%sf" % len(vector), *vector)


def author_rerank(
    db_path: str,
    paper_results: List[Tuple],
    time_weight: float = 0.3,
    relevance_weight: float = 0.5,
    count_weight: float = 0.2
) -> List[Dict]:
    """
    基于论文搜索结果对作者进行重排，从数据库中获取作者详细信息
    
    Args:
        db_path: SQLite 数据库路径
        paper_results: paper_search 返回的结果列表，每个元素包含
                      (paper_id, title, keywords, publish_time, venue, authors, distance)
        time_weight: 时效性权重
        relevance_weight: 相关性权重
        count_weight: 论文数量权重
    
    Returns:
        重排后的作者列表，每个元素包含作者信息和综合得分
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
            count_score = min(1, total_paper_count / 10)
            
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
                'papers': sorted(papers, key=lambda x: x['distance'])
            }
        
        sorted_authors = sorted(author_scores.values(), key=lambda x: x['score'], reverse=True)
        
        return sorted_authors
        
    finally:
        db.close()


def author_rerank_detailed(
    db_path: str,
    paper_results: List[Tuple],
    time_weight: float = 0.3,
    relevance_weight: float = 0.5,
    count_weight: float = 0.2,
    verbose: bool = True
) -> List[Dict]:
    """
    详细版作者重排，从数据库中获取作者详细信息
    
    Args:
        db_path: SQLite 数据库路径
        paper_results: paper_search 返回的结果列表
        time_weight: 时效性权重
        relevance_weight: 相关性权重
        count_weight: 论文数量权重
        verbose: 是否打印详细信息
    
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
        
        if verbose:
            print(f"总共找到 {len(author_ids)} 位作者")
        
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
            count_score = min(1, total_paper_count / 10)
            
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
        
        if verbose:
            print("\n重排结果:")
            print("=" * 80)
            for i, author in enumerate(sorted_authors, 1):
                print(f"{i}. {author['name']}")
                print(f"   学者ID: {author['scholar_id']}")
                print(f"   部门: {author['department']}")
                print(f"   总论文数: {author['total_paper_count']}")
                print(f"   综合得分: {author['score']:.4f}")
                print(f"   搜索结果论文数: {author['paper_count']}")
                print(f"   平均相关性: {author['avg_relevance']:.4f}")
                print(f"   平均时效性: {author['avg_time_score']:.4f}")
                print(f"   数量得分: {author['count_score']:.4f}")
                print("-" * 80)
        
        return sorted_authors
        
    finally:
        db.close()


if __name__ == "__main__":
    from academic_paper_search import paper_search
    
    db_path = r"D:\hjf\academic-recommendation-system\backend\data\papers.db"
    
    search_results = paper_search(query="机器学习", top_k=100, test_mode=False)
    
    print(f"搜索到 {len(search_results)} 篇论文")
    
    reranked_authors = author_rerank_detailed(
        db_path,
        search_results,
        time_weight=0.3,
        relevance_weight=0.5,
        count_weight=0.2,
        verbose=True
    )
    
    print(f"\n重排后共 {len(reranked_authors)} 位作者")
