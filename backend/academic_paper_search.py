import sqlite3
import sqlite_vec
import struct
import time
from typing import List, Tuple
from query_expand import query_expand
from embedding import get_embedding


def serialize_f32(vector: List[float]) -> bytes:
    """serializes a list of floats into a compact "raw bytes" format"""
    return struct.pack("%sf" % len(vector), *vector)


def paper_search(
    db_path: str = r"D:\hjf\academic-recommendation-system\backend\data\papers.db",
    query: str = None,
    top_k: int = 100,
    test_mode: bool = True
) -> List[Tuple]:
    """
    优化的学术论文搜索功能
    
    Args:
        db_path: SQLite 数据库路径
        query: 查询的问题
        top_k: 返回结果数量
        test_mode: 是否运行测试并打印结果
    
    Returns:
        搜索结果列表，每个元素包含论文详情和距离
    """
    # 连接数据库并启用优化
    db = sqlite3.connect(db_path)
    db.enable_load_extension(True)
    sqlite_vec.load(db)
    db.enable_load_extension(False)
    
    # 设置SQLite性能优化参数
    db.execute("PRAGMA cache_size = 10000")  # 增加缓存
    db.execute("PRAGMA temp_store = memory")  # 使用内存临时表
    db.execute("PRAGMA mmap_size = 268435456")  # 启用内存映射
    
    try:
        # 记录开始时间
        start_time = time.time()
        
        # 优化的搜索论文函数
        def search_papers(query_vector, top_k=50):
            """搜索论文并返回原 papers 表内容"""
            results = db.execute(
                """
                  SELECT
                    p.paper_id,
                    p.title,
                    p.keywords,
                    p.publish_time,
                    p.venue,
                    p.original_author,
                    GROUP_CONCAT(s.name, '; ') AS authors,
                    distance
                  FROM vec_papers vp
                  LEFT JOIN papers p ON p.vector_id = vp.vector_id
                  LEFT JOIN paper_authors pa ON p.paper_id = pa.paper_id
                  LEFT JOIN scholars s ON pa.scholar_id = s.scholar_id
                  WHERE vp.embedding MATCH ?
                  AND k = ?
                  GROUP BY p.paper_id
                  ORDER BY distance
                """,
                [serialize_f32(query_vector), top_k],
            ).fetchall()
            
            return results
        
        # 使用默认测试向量（如果未提供）
        query_expanded = query_expand(query)
        query_vector = get_embedding([query_expanded])[query_expanded]
        if query_vector is None:
            query_vector = [0.5] * 1024  # 示例查询向量
            print("传入向量为空，此时使用的是默认测试查询向量")
        
        # 执行搜索
        search_results = search_papers(query_vector, top_k=top_k)
        
        # 计算并输出耗时
        end_time = time.time()
        print(f"查询耗时: {end_time - start_time:.4f} 秒")
        
        # 打印结果（如果在测试模式）
        if test_mode:
            print("\nSearch results with paper details:")
            print("=" * 80)
            for row in search_results:
                paper_id, title, keywords, publish_time, venue, original_authors, authors, distance = row
                print(f"Paper ID: {paper_id}")
                print(f"Title: {title}")
                print(f"Keywords: {keywords}")
                print(f"Publish Time: {publish_time}")
                print(f"Venue: {venue}")
                print(f"Original Authors: {original_authors}")
                print(f"Authors: {authors}")
                print(f"Distance: {distance:.6f}")
                print("-" * 80)
        
        return query_expanded,search_results
        
    finally:
        # 确保数据库连接关闭
        db.close()

# 测试函数
if __name__ == "__main__":
    query_expanded,search_results = paper_search(query= '引文',  top_k=10 , test_mode=False)
    print(f"结果类型: {type(search_results)}")
    print(f"结果数量: {len(search_results)}")