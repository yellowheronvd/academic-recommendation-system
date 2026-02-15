import sqlite3
import sqlite_vec
import struct
from typing import List, Tuple, Dict
from datetime import datetime
from collections import defaultdict
import json
import math
from dotenv import load_dotenv
import os
from http import HTTPStatus
import dashscope
load_dotenv()
api_key=os.getenv("rerank_API_KEY")

def serialize_f32(vector: List[float]) -> bytes:
    return struct.pack("%sf" % len(vector), *vector)

def author_rerank(
    db_path: str = r"D:\hjf\academic-recommendation-system\backend\data\papers.db",
    paper_results: List[Tuple] = None,
    original_query: str = None,
) -> List[Dict]:
    """
    详细版作者重排，从数据库中获取作者详细信息
    
    Args:
        db_path: SQLite 数据库路径
        paper_results: paper_search 返回的结果列表
        original_query: 原始查询字符串（expand前的query），用于text_rerank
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
    
    rerank_scores = {}
    if original_query:
        try:
            resp = dashscope.TextReRank.call(
                model="qwen3-rerank",
                api_key=api_key,
                query=original_query,
                documents=[paper[1] + " " + paper[2] for paper in paper_results],
                return_documents=True,
                instruct="Given a web search query, retrieve relevant passages that answer the query."
            )
            if resp.status_code == HTTPStatus.OK:
                for result in resp.output.results:
                    rerank_scores[result.index] = result.relevance_score
            else:
                print(f"Rerank API error: {resp}")
        except Exception as e:
            print(f"Rerank API exception: {e}")
    
    try:
        author_papers = defaultdict(list)
        author_ids = set()
        
        for paper_idx, paper in enumerate(paper_results):
            paper_id, title, keywords, publish_time, venue, original_authors, authors, distance = paper
            
            if authors:
                author_list = [a.strip() for a in authors.split(';') if a.strip()]
                
                for author_name in author_list:
                    author_papers[author_name].append({
                        'paper_id': paper_id,
                        'title': title,
                        'keywords': keywords,
                        'publish_time': publish_time,
                        'venue': venue,
                        'original_authors': original_authors,
                        'authors': authors,
                        'distance': distance,
                        'paper_index': paper_idx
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
            
            base_scores = []
            time_scores = []
            
            for paper in papers:
                paper_index = paper['paper_index']
                if paper_index in rerank_scores:
                    relevance_score = rerank_scores[paper_index]
                else:
                    distance = paper['distance']
                    relevance_score = 1 / (1 + distance)
                
                publish_time = paper['publish_time']
                if publish_time:
                    try:
                        if isinstance(publish_time, str):
                            publish_time = int(publish_time[:4])
                        else:
                            publish_time = int(publish_time)
                        
                        years_diff = current_year - publish_time
                        # 使用指数衰减函数计算时间衰减因子
                        decay_rate = 0.1  # 可调节的衰减率
                        time_decay = math.exp(-decay_rate * years_diff)
                    except (ValueError, TypeError):
                        time_decay = 0.5
                else:
                    time_decay = 0.5
                
                # 计算基础分数：相关性乘以时间衰减因子
                base_score = relevance_score * time_decay
                base_scores.append(base_score)
                time_scores.append(time_decay)
            
            # 计算相关性和数量的平衡分数
            # 1. 计算加权基础分数总和（对低相关论文进行惩罚）
            weighted_base_scores = []
            for base_score in base_scores:
                # 对低相关论文进行惩罚，提高高相关论文的权重
                if base_score < 0.3:
                    # 低相关论文权重减半
                    weighted_base = base_score * 0.5
                elif base_score < 0.6:
                    # 中相关论文权重保持不变
                    weighted_base = base_score
                else:
                    # 高相关论文权重增加20%
                    weighted_base = base_score * 1.2
                weighted_base_scores.append(weighted_base)
            total_weighted_base = sum(weighted_base_scores)
            
            # 2. 计算质量调节因子（基于最高相关论文的质量）
            if base_scores:
                max_base_score = max(base_scores)
                quality_factor = 0.5 + 0.5 * max_base_score  # 最高相关论文质量越高，因子越大
            else:
                quality_factor = 0
            
            # 3. 计算数量调节因子（使用对数函数，但对低质量论文进行限制）
            if paper_count > 0:
                # 基础数量因子
                base_quantity_factor = math.log(paper_count + 1) / math.log(10)
                # 根据论文平均质量调整数量因子
                avg_base_score = sum(base_scores) / len(base_scores)
                if avg_base_score < 0.3:
                    # 平均质量低时，数量因子减半
                    quantity_factor = base_quantity_factor * 0.5
                elif avg_base_score < 0.6:
                    # 平均质量中等时，数量因子保持不变
                    quantity_factor = base_quantity_factor
                else:
                    # 平均质量高时，数量因子增加20%
                    quantity_factor = base_quantity_factor * 1.2
                quantity_factor = min(quantity_factor, 1.0)  # 最多为1
            else:
                quantity_factor = 0
            
            # 4. 计算最终分数：加权基础分数 × 质量因子 × 数量因子
            final_score = total_weighted_base * quality_factor * quantity_factor
            
            # 计算平均值用于展示
            avg_relevance = sum(base_scores) / len(base_scores) if base_scores else 0
            avg_time = sum(time_scores) / len(time_scores) if time_scores else 0
            
            author_info = author_info_map[author_name]
            total_paper_count = author_info['paper_count'] if author_info['paper_count'] else paper_count
            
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
                'quantity_factor': quantity_factor,
                'papers': sorted(papers, key=lambda x: x['distance'])
            }
        
        sorted_authors = sorted(author_scores.values(), key=lambda x: x['score'], reverse=True)
        
        # 转换为前端友好的格式
        formatted_authors = []
        for author in sorted_authors:
            formatted_author = {
                "name": author['name'],
                "department": author['department'],
                "id": author['scholar_id'].split('_')[-1],  # 去掉前缀 'scholar_'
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
                        "similarity_score": round(1 / (1 + paper['distance']), 4),
                        "authors": paper.get('original_authors', paper.get('authors', ''))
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
    original_query = "基于多维特征的引文扩散模式预测研究"
    time1 = time.time()
    query_expanded, search_results = paper_search(query=original_query, top_k=20, test_mode=False)
    time2 = time.time()
    print(f"搜索到 {len(search_results)} 篇论文")
    
    reranked_authors = author_rerank(
        db_path,
        search_results,
        original_query=original_query,
    )
    time3 = time.time()
    print(f"检索耗时: {time2 - time1:.4f} 秒")
    print(f"重排耗时: {time3 - time2:.4f} 秒")

    print(f"\n重排后共 {len(reranked_authors)} 位作者")
    
    # 输出前端格式的JSON数据
    json_output = convert_to_frontend_format(reranked_authors)
    print("\n前端可用的JSON格式数据:")
    print(json_output)