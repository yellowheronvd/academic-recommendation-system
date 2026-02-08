import sqlite3
from typing import List, Tuple
from academic_author_search import author_search


def search_author_by_name(
    db_path: str = r"D:\hjf\academic-recommendation-system\backend\data\papers.db",
    author_name: str = '',
    top_k: int = 5,
    test_mode: bool = True
) -> List[Tuple]:
    """
    使用作者名称进行模糊查找，返回相似学者
    
    Args:
        db_path: SQLite 数据库路径
        author_name: 作者名称（支持模糊匹配）
        top_k: 返回结果数量
        test_mode: 是否运行测试并打印结果
    
    Returns:
        搜索结果列表，每个元素包含学者详情和距离
    """
    # 连接数据库
    db = sqlite3.connect(db_path)
    try:
        # 模糊搜索学者，按论文数量降序排序
        search_term = f"%{author_name}%"
        results = db.execute(
            """
            SELECT scholar_id, name, department, paper_count 
            FROM scholars 
            WHERE name LIKE ?
            ORDER BY paper_count DESC
            """,
            (search_term,)
        ).fetchall()
        
        if not results:
            print(f"未找到名称包含 '{author_name}' 的学者")
            return []
        
        # 如果有多个结果，让用户选择
        if len(results) > 1:
            print(f"找到 {len(results)} 个名称包含 '{author_name}' 的学者:")
            print("=" * 80)
            for i, (scholar_id, name, dept, paper_count) in enumerate(results):
                print(f"{i+1}. 姓名: {name}")
                print(f"   部门: {dept}")
                print(f"   论文数量: {paper_count}")
                print(f"   学者ID: {scholar_id}")
                print("-" * 80)
            
            # 提示用户选择
            while True:
                try:
                    choice = int(input("请输入序号选择学者: "))
                    if 1 <= choice <= len(results):
                        selected = results[choice-1]
                        break
                    else:
                        print(f"请输入 1 到 {len(results)} 之间的序号")
                except ValueError:
                    print("请输入有效的数字")
        else:
            # 只有一个结果，直接选择
            selected = results[0]
        
        # 提取学者ID的数字部分
        # selected[0] 是 scholar_id，例如 'scholar_2212005'
        scholar_id_num = selected[0].split('_')[1]
        
        # 调用 author_search 函数
        search_results = author_search(
            db_path=db_path,
            scholar_id=scholar_id_num,
            top_k=top_k,
            test_mode=test_mode
        )
        
        return search_results
    finally:
        db.close()


# 测试函数
if __name__ == "__main__":
    search_results = search_author_by_name(author_name="zhang", top_k=10)
    print(f"找到 {len(search_results)} 个相似学者")
