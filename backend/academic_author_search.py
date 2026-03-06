import sqlite3
import sqlite_vec
import struct
import re
from typing import List, Optional, Tuple


def serialize_f32(vector: List[float]) -> bytes:
    """serializes a list of floats into a compact "raw bytes" format"""
    return struct.pack("%sf" % len(vector), *vector)


def deserialize_f32(b: bytes) -> List[float]:
    """deserializes bytes back to a list of floats"""
    import struct
    return list(struct.unpack("%sf" % (len(b) // 4), b))


def resolve_scholar_to_author_int(db: sqlite3.Connection, scholar_id_input: str) -> Optional[int]:
    """
    解析学者ID到作者向量表中的整数ID
    
    逻辑：
    1. 首先尝试在 scholars 表中精确匹配 scholar_id
    2. 如果失败，尝试提取末尾数字作为 author_id 在 vec_authors 表中查找
    3. 如果都失败，返回 None
    """
    # 1) 尝试完整scholar_id匹配
    try:
        # 尝试直接匹配（不加前缀）
        r2 = db.execute("SELECT vector_id FROM scholars WHERE scholar_id = ?", (str(scholar_id_input),)).fetchone()
        if r2 and r2[0] is not None:
            return int(r2[0])
        
        # 尝试匹配带 scholar_ 前缀的格式
        prefixed_id = f"scholar_{scholar_id_input}"
        r2 = db.execute("SELECT vector_id FROM scholars WHERE scholar_id = ?", (prefixed_id,)).fetchone()
        if r2 and r2[0] is not None:
            return int(r2[0])
    except Exception:
        pass
    return None


def get_author_papers(db: sqlite3.Connection, scholar_id: str, limit: int = 20):
    """
    获取学者的论文列表
    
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
    top_k: int = 5,
    test_mode: bool = True
) -> List[dict]:
    """
    学术学者相似性搜索功能
    
    Args:
        db_path: SQLite 数据库路径
        scholar_id: 被查询的学者ID，如果为 None 且 test_mode 为 True，则使用默认测试学者
        top_k: 返回结果数量
        test_mode: 是否运行测试并打印结果
    
    Returns:
        搜索结果列表，每个元素包含学者详情和距离，第一个学者包含其论文列表
    """
    # 连接数据库
    db = sqlite3.connect(db_path)
    db.enable_load_extension(True)
    sqlite_vec.load(db)
    db.enable_load_extension(False)
     # 确保 scholar_id 格式正确
    if not scholar_id.startswith('scholar_'):
        scholar_id = f'scholar_{scholar_id}'
    
    try:
        # 搜索相似学者函数
        def search_similar_authors(scholar_id: str, top_k: int = 20):
            """搜索与指定学者相似的其他学者并返回学者详情"""
            # 首先获取目标学者的向量ID
            # 不再自动添加前缀，让 resolve_scholar_to_author_int 函数处理不同格式
            author_int = resolve_scholar_to_author_int(db, scholar_id)
            if author_int is None:
                raise ValueError(f"无法找到学者: {scholar_id}")
            
            # 获取该学者的嵌入向量
            row = db.execute("SELECT embedding FROM vec_authors WHERE author_id = ?", (author_int,)).fetchone()
            if row is None or row[0] is None:
                raise ValueError(f"学者 {scholar_id} ({author_int}) 在 vec_authors 中没有 embedding")
            
            query_embedding = row[0]
            
            # 搜索相似学者
            results = db.execute(
                """
                  SELECT
                    s.scholar_id,
                    s.name,
                    s.department,
                    s.paper_count,
                    s.llm_explain,
                    va.distance
                  FROM vec_authors va
                  LEFT JOIN scholars s ON s.vector_id = va.author_id
                  WHERE va.embedding MATCH ?
                  AND k = ?
                  ORDER BY va.distance
                """,
                [query_embedding, top_k],
            ).fetchall()
            
            return results
        
        # 执行搜索
        search_results = search_similar_authors(scholar_id, top_k=top_k)
        
        # 转换为前端友好的格式
        formatted_authors = []
        for i, row in enumerate(search_results):
            scholar_id_result, name, department, paper_count, llm_explain, distance = row
            
            # 构建基本作者信息
            formatted_author = {
                "name": name,
                "department": department,
                "id": scholar_id_result.split('_')[-1],  # 去掉前缀 'scholar_'
                "total_paper_count": paper_count,
                "paper_count_in_results": paper_count,
                "llm_explain": llm_explain,
                "search_score": round(1 / (1 + distance), 4),
                "related_papers": []
            }
            
            # 为第一个作者添加论文列表
            if i == 0:
                papers = get_author_papers(db, scholar_id_result)
                formatted_author["related_papers"] = [
                    {
                        "title": paper[1],
                        "venue": paper[2],
                        "keywords": paper[3],
                        "publish_time": paper[4],
                        "similarity_score": 1.0,  # 直接关联的论文，相似度设为1
                        "authors": paper[5]
                    }
                    for paper in papers
                ]
            
            formatted_authors.append(formatted_author)
        
        # 打印结果（如果在测试模式）
        if test_mode:
            print(f"\n与学者 {scholar_id} 相似的学者搜索结果:")
            print("=" * 80)
            for i, author in enumerate(formatted_authors):
                print(f"{i+1}. 学者ID: {author['id'][8:]}")  # 去掉'scholar_'前缀
                print(f"   姓名: {author['name']}")
                print(f"   部门: {author['department']}")
                print(f"   论文数量: {author['total_paper_count']}")
                print(f"   LLM 概括: {author['llm_explain']}")
                print(f"   搜索分数: {author['search_score']}")
                
                # 打印论文列表（如果有）
                if i == 0 and author['related_papers']:
                    print(f"   论文列表 ({len(author['related_papers'])} 篇):")
                    for j, paper in enumerate(author['related_papers']):
                        print(f"     {j+1}. {paper['title']}")
                        print(f"        期刊: {paper['venue']}")
                        print(f"        发表时间: {paper['publish_time']}")
                
                print("-" * 80)
        
        return formatted_authors
        
    finally:
        # 确保数据库连接关闭
        db.close()


# 测试函数
if __name__ == "__main__":
    search_results = author_search(scholar_id='2212005', top_k=10)
    print(type(search_results))
    print(f"找到 {len(search_results)} 个相似学者")