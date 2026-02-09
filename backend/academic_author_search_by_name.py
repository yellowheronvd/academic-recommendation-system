import sqlite3
from typing import List, Tuple
from academic_author_search import author_search


def search_author_by_name(
    db_path: str = r"D:\hjf\academic-recommendation-system\backend\data\papers.db",
    author_name: str = '',
    top_k: int = 5,
    test_mode: bool = True
) -> dict:
    """
    使用作者名称进行模糊查找，返回相似学者
    
    Args:
        db_path: SQLite 数据库路径
        author_name: 作者名称（支持模糊匹配）
        top_k: 返回结果数量
        test_mode: 是否运行测试并打印结果
    
    Returns:
        包含以下字段的字典：
        - results: 搜索结果列表，每个元素包含学者详情和距离
        - need_selection: 布尔值，指示是否需要用户选择
        - candidates: 当 need_selection 为 True 时，包含候选学者列表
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
            if test_mode:
                print(f"未找到名称包含 '{author_name}' 的学者")
            return {
                "results": [],
                "need_selection": False,
                "candidates": []
            }
        
        # 如果有多个结果，返回候选列表
        results = results[:20]
        if len(results) > 1:
            if test_mode:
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
                
                # 提取学者ID的数字部分
                scholar_id_num = selected[0].split('_')[1]
                
                # 调用 author_search 函数
                search_results = author_search(
                    db_path=db_path,
                    scholar_id=scholar_id_num,
                    top_k=top_k,
                    test_mode=test_mode
                )
                
                return {
                    "results": search_results,
                    "need_selection": False,
                    "candidates": []
                }
            else:
                # 在非测试模式下，返回候选列表
                candidates = []
                for i, (scholar_id, name, dept, paper_count) in enumerate(results):
                    candidates.append({
                        "index": i + 1,
                        "scholar_id": scholar_id,
                        "name": name,
                        "department": dept,
                        "paper_count": paper_count
                    })
                
                return {
                    "results": [],
                    "need_selection": True,
                    "candidates": candidates
                }
        else:
            # 只有一个结果，直接选择
            selected = results[0]
            
            # 提取学者ID的数字部分
            scholar_id_num = selected[0].split('_')[1]
            
            # 调用 author_search 函数
            search_results = author_search(
                db_path=db_path,
                scholar_id=scholar_id_num,
                top_k=top_k,
                test_mode=test_mode
            )
            
            return {
                "results": search_results,
                "need_selection": False,
                "candidates": []
            }
    finally:
        db.close()


# 测试函数
if __name__ == "__main__":
    result = search_author_by_name(author_name="zhang", top_k=10)
    if result["need_selection"]:
        print(f"找到 {len(result['candidates'])} 个名称包含 'zhang' 的学者，请选择：")
        for candidate in result['candidates']:
            print(f"{candidate['index']}. 姓名: {candidate['name']}")
            print(f"   部门: {candidate['department']}")
            print(f"   论文数量: {candidate['paper_count']}")
            print(f"   学者ID: {candidate['scholar_id']}")
            print("-" * 80)
    else:
        print(f"找到 {len(result['results'])} 个相似学者")
        for i, scholar in enumerate(result['results']):
            print(f"{i+1}. 姓名: {scholar[1]}")
            print(f"   部门: {scholar[2]}")
            print(f"   论文数量: {scholar[3]}")
            print(f"   简介: {scholar[4]}")
            print(f"   相似度: {1 - scholar[5]:.2f}")
            print("-" * 80)
