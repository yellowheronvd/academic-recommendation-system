import sqlite3
import sqlite_vec
import struct
from typing import List, Optional, Dict


def serialize_f32(vector: List[float]) -> bytes:
    """serializes a list of floats into a compact "raw bytes" format"""
    return struct.pack("%sf" % len(vector), *vector)


def get_author_info(db: sqlite3.Connection, scholar_id: str) -> Optional[Dict]:
    """
    获取学者基本信息
    
    Args:
        db: 数据库连接
        scholar_id: 学者ID
    
    Returns:
        学者基本信息字典
    """
    # 确保 scholar_id 格式正确
    if not scholar_id.startswith('scholar_'):
        scholar_id = f'scholar_{scholar_id}'
    
    # 查询学者基本信息
    row = db.execute(
        "SELECT scholar_id, name, department, paper_count, llm_explain FROM scholars WHERE scholar_id = ?",
        (scholar_id,)
    ).fetchone()
    
    if not row:
        return None
    
    scholar_id_result, name, department, paper_count, llm_explain = row
    
    return {
        "name": name,
        "department": department,
        "id": scholar_id_result.split('_')[-1],  # 去掉前缀 'scholar_'
        "total_paper_count": paper_count,
        "llm_explain": llm_explain
    }


def get_author_papers(db: sqlite3.Connection, scholar_id: str, limit: int = 10):
    """
    获取学者的最新论文列表
    
    Args:
        db: 数据库连接
        scholar_id: 学者ID
        limit: 返回论文数量上限
    
    Returns:
        论文列表
    """
    # 确保 scholar_id 格式正确
    if not scholar_id.startswith('scholar_'):
        scholar_id = f'scholar_{scholar_id}'
    
    # 查询学者的论文，按发表时间降序排序获取最新的论文
    papers = db.execute(
        """
        SELECT p.paper_id, p.title, p.venue, p.keywords, p.publish_time, p.original_author
        FROM papers p
        JOIN paper_authors pa ON p.paper_id = pa.paper_id
        WHERE pa.scholar_id = ?
        ORDER BY p.publish_time DESC
        LIMIT ?
        """,
        [scholar_id, limit]
    ).fetchall()
    
    return papers


def author_search(
    db_path: str = r"D:\hjf\academic-recommendation-system\backend\data\papers.db",
    scholar_id: str = None,
    top_k: int = 10
) -> Dict:
    """
    学者信息检索功能
    
    Args:
        db_path: SQLite 数据库路径
        scholar_id: 学者ID
        top_k: 返回论文数量上限
    
    Returns:
        包含学者基本信息和最新论文的字典
    """
    # 连接数据库
    db = sqlite3.connect(db_path)
    db.enable_load_extension(True)
    sqlite_vec.load(db)
    db.enable_load_extension(False)
    
    try:
        # 获取学者基本信息
        author_info = get_author_info(db, scholar_id)
        if not author_info:
            return {"error": f"学者 {scholar_id} 未找到"}
        
        # 获取学者最新论文
        papers = get_author_papers(db, scholar_id, limit=top_k)
        
        # 格式化论文信息
        formatted_papers = [
            {
                "title": paper[1],
                "venue": paper[2],
                "keywords": paper[3],
                "publish_time": paper[4],
                "authors": paper[5]
            }
            for paper in papers
        ]
        
        # 构建返回结果
        result = {
            "scholar": author_info,
            "latest_papers": formatted_papers,
            "paper_count": len(formatted_papers)
        }
        
        return result
        
    finally:
        # 确保数据库连接关闭
        db.close()


# 测试函数
if __name__ == "__main__":
    result = author_search(scholar_id='2212005')
    if "error" in result:
        print(result["error"])
    else:
        print(f"学者信息:")
        print(f"姓名: {result['scholar']['name']}")
        print(f"部门: {result['scholar']['department']}")
        print(f"ID: {result['scholar']['id']}")
        print(f"论文总数: {result['scholar']['total_paper_count']}")
        print(f"研究领域: {result['scholar']['llm_explain']}")
        print(f"\n最新 {result['paper_count']} 篇论文:")
        for i, paper in enumerate(result['latest_papers']):
            print(f"{i+1}. {paper['title']}")
            print(f"   期刊: {paper['venue']}")
            print(f"   发表时间: {paper['publish_time']}")
            print(f"   作者: {paper['authors']}")
            print()