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


def author_search(
    db_path: str = r"D:\hjf\academic-recommendation-system\backend\data\papers.db",
    scholar_id: Optional[str] = None,
    top_k: int = 5,
    test_mode: bool = True
) -> List[Tuple]:
    """
    学术学者相似性搜索功能
    
    Args:
        db_path: SQLite 数据库路径
        scholar_id: 被查询的学者ID，如果为 None 且 test_mode 为 True，则使用默认测试学者
        top_k: 返回结果数量
        test_mode: 是否运行测试并打印结果
    
    Returns:
        搜索结果列表，每个元素包含学者详情和距离
    """
    # 连接数据库
    db = sqlite3.connect(db_path)
    db.enable_load_extension(True)
    sqlite_vec.load(db)
    db.enable_load_extension(False)
    
    try:
        # 搜索相似学者函数
        def search_similar_authors(scholar_id: str, top_k: int = 10):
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
        
        # 如果未提供学者ID，使用默认测试学者（例如数据库中的第一个学者）
        if scholar_id is None:
            first_scholar = db.execute("SELECT scholar_id FROM scholars LIMIT 1").fetchone()
            if first_scholar:
                scholar_id = first_scholar[0]
                print(f"传入学者ID为空，此时使用的是默认测试学者: {scholar_id}")
            else:
                print("数据库中没有学者数据")
                return []
        
        # 执行搜索
        search_results = search_similar_authors(scholar_id, top_k=top_k)
        
        # 打印结果（如果在测试模式）
        if test_mode:
            print(f"\n与学者 {scholar_id} 相似的学者搜索结果:")
            print("=" * 80)
            for i, row in enumerate(search_results):
                scholar_id_result, name, department, paper_count, llm_explain, distance = row
                print(f"{i+1}. 学者ID: {scholar_id_result[8:]}")  # 去掉'scholar_'前缀
                print(f"   姓名: {name}")
                print(f"   部门: {department}")
                print(f"   论文数量: {paper_count}")
                print(f"   LLM 概括: {llm_explain}")
                print(f"   距离: {distance}")
                print("-" * 80)
        
        return search_results
        
    finally:
        # 确保数据库连接关闭
        db.close()


# 测试函数
if __name__ == "__main__":
    search_results = author_search(scholar_id='2212005', top_k=10)
    print(type(search_results))
    print(f"找到 {len(search_results)} 个相似学者")