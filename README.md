# 学术推荐系统

#### 介绍
针对学校科研中心难以在校外跨学科科研合作中精准匹配校内学者的问题，利用全校师生发表论文数据，构建基于RAG架构的智能推荐系统，提高寻找相关学者的速度和精度。

#### 批量构建向量库

使用 embed_paper中`BatchEmbeddingProcessor` 类批量处理论文数据，构建向量库。支持保存点功能，可在意外中断后继续处理。由于服务器上 openai_client.batches 的调用缺失，改为使用 HTTP 请求并添加了 requests 与兼容的 base URL

**使用示例**：
```python
from backend.embed_paper import PaperEmbedding, BatchEmbeddingProcessor

# 初始化嵌入器
embedder = PaperEmbedding()

# 初始化批量处理器
processor = BatchEmbeddingProcessor(embedder)

# 准备论文数据
paper_data_map = {
    'paper_id@@@author@@@title': {
        'title': '论文标题',
        'keywords': '关键词1,关键词2',
        'paper journal/conference name': '期刊/会议名称',
        'paper subject': '学科领域'
    },
    # 更多论文...
}

# 处理批量嵌入
processor.process_batch(paper_data_map)
```

#### 查询嵌入

使用 `QueryEmbeddingProcessor` 类处理查询嵌入，支持并发处理多个查询。

**使用示例**：
```python
from backend.embed_paper import PaperEmbedding, QueryEmbeddingProcessor

# 初始化嵌入器
embedder = PaperEmbedding()

# 初始化查询处理器
processor = QueryEmbeddingProcessor(embedder)

# 示例查询
queries = ["深度学习", "自然语言处理", "计算机视觉"]

# 并发处理查询
results = processor.embed_queries(queries, concurrent=True)
```