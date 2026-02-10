# 学术推荐系统

#### 介绍
针对学校科研中心难以在校外跨学科科研合作中精准匹配校内学者的问题，利用全校师生发表论文数据，构建基于RAG架构的智能推荐系统，提高寻找相关学者的速度和精度。

graph的框架

graph TD
    A[route_node] --> B[field_search_node]
    A --> C[id_search_node]
    A --> D[name_search_node]
    A --> E[clarification_node]
    B --> F{results}
    C --> F
    D --> F
    E --> A
    F --> G[generation_node]
    G --> H[feedback]
    H --> A

academic_paper_search.py：
    def paper_search(
        db_path: str = r"D:\hjf\academic-recommendation-system\backend\data\papers.db",
        query_vector: Optional[List[float]] = None,
        top_k: int = 5,
        test_mode: bool = True
    ) -> List[Tuple]:
    Args:
        db_path: SQLite 数据库路径
        query_vector: 查询向量，如果为 None 则使用默认测试向量
        top_k: 返回结果数量
        test_mode: 是否运行测试并打印结果
    Returns:
        搜索结果列表，每个元素包含论文详情和距离
    List[Tuple[
    str,        # paper_id      —— 论文唯一标识符（字符串）
    str,        # title         —— 论文标题
    str,        # keywords      —— 关键词（通常为逗号分隔的字符串）
    str,        # abstract      —— 摘要
    str,        # authors       —— 作者列表（通常为分号或逗号分隔）
    str,        # conference    —— 发表会议/期刊名称
    str,        # year          —— 发表年份（字符串形式，如 "2023"）
    float       # distance      —— 与查询向量的相似度距离（数值越小越相似）
    ]]

academic_author_search.py：
    def author_search(
        db_path: str = r"D:\hjf\academic-recommendation-system\backend\data\papers.db",
        scholar_id: Optional[str] = None, # 被查询的学者的学工号
        top_k: int = 5,
        test_mode: bool = True
    ) -> List[Tuple]:
    Args:
        db_path: SQLite 数据库路径
        scholar_id: 被查询的学者的学工号，如果为 None 且 test_mode 为 True，则使用默认测试学者
        top_k: 返回结果数量
        test_mode: 是否运行测试并打印结果
    Returns:
        搜索结果列表，每个元素包含学者详情和距离
    List[Tuple[
    str,        # scholar_id    —— 学者唯一标识符（字符串，格式为 'scholar_'+学工号）
    str,        # name          —— 学者姓名
    str,        # department    —— 所属院系/部门
    int,        # paper_count   —— 发表论文数量（整数）
    text,       # llm_explain   —— 基于LLM的学者介绍（文本）
    float       # distance      —— 与查询向量的相似度距离（数值越小越相似）
    ]]

academic_author_search_by_name.py：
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
    List[Tuple[
    str,        # scholar_id    —— 学者唯一标识符（字符串，格式为 'scholar_'+学工号）
    str,        # name          —— 学者姓名
    str,        # department    —— 所属院系/部门
    int,        # paper_count   —— 发表论文数量（整数）
    text,       # llm_explain   —— 基于LLM的学者介绍（文本）
    float       # distance      —— 与查询向量的相似度距离（数值越小越相似）
    ]]

author_rerank.py：
    def author_rerank(
        db_path: str,
        paper_results: List[Tuple],
        original_query: str = None,
        time_weight: float = 0.3,
        relevance_weight: float = 0.5,
        count_weight: float = 0.2,
    ) -> List[Dict]:
    Args:
        db_path: SQLite 数据库路径
        paper_results: paper_search 返回的结果列表
        original_query: 原始查询字符串（expand前的query），用于text_rerank
        time_weight: 时效性权重
        relevance_weight: 相关性权重
        count_weight: 论文数量权重
    
    Returns:
        重排后的作者列表，包含详细的评分信息


