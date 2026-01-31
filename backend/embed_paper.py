import numpy as np
import dashscope
import os
import pickle
import warnings
import time
import threading
import sqlite3
from typing import Dict, List, Tuple
import pandas as pd
from functools import lru_cache
from dotenv import load_dotenv
import faiss
load_dotenv()
dashscope.base_http_api_url = 'https://dashscope.aliyuncs.com/api/v1'
dashscope.api_key = os.getenv("embedding_API_KEY")
if not dashscope.api_key:
    raise ValueError("embedding_API_KEY environment variable is not set")

# 忽略 tqdm 警告
try:
    from tqdm import TqdmWarning
    warnings.filterwarnings("ignore", category=TqdmWarning)
except ImportError:
    pass

# 使用标准tqdm
from tqdm import tqdm

# 检测是否有GPU可用
has_gpu = faiss.get_num_gpus() > 0

class RateLimiter:
    """速率限制器，确保每分钟不超过50次调用"""
    def __init__(self, max_calls: int = 50, period: int = 60):
        self.max_calls = max_calls
        self.period = period
        self.calls = []
        self.lock = threading.Lock()
    
    def __call__(self):
        """调用前检查速率限制"""
        with self.lock:
            now = time.time()
            # 清理过期的调用记录
            self.calls = [t for t in self.calls if now - t < self.period]
            
            # 检查是否超过限制
            if len(self.calls) >= self.max_calls:
                # 计算需要等待的时间
                oldest_call = self.calls[0]
                wait_time = self.period - (now - oldest_call)
                if wait_time > 0:
                    print(f"⏳ 速率限制：等待 {wait_time:.2f} 秒")
                    time.sleep(wait_time)
                # 再次清理
                now = time.time()
                self.calls = [t for t in self.calls if now - t < self.period]
            
            # 记录本次调用
            self.calls.append(time.time())

class PaperEmbedding:
    """使用 dashscope TextEmbedding 的轻量嵌入器（text-embedding-v4，1024维）。"""
    def __init__(self, use_gpu: bool = True, model_path: str = None):
        self.model_name = "text-embedding-v4"
        self.embedding_dim = 1024
        self.rate_limiter = RateLimiter(max_calls=50, period=60)

    def _call_embeddings(self, inputs: List[str]) -> np.ndarray:
        if not inputs:
            return np.zeros((0, self.embedding_dim), dtype=np.float32)

        # 检查速率限制
        self.rate_limiter()

        resp = dashscope.TextEmbedding.call(
            model=self.model_name,
            input=inputs,
            dimension=self.embedding_dim
        )

        embs = []
        for item in resp.output.get('embeddings', []):
            embs.append(item.get('embedding'))

        return np.array(embs, dtype=np.float32)

    @lru_cache(maxsize=200)
    def _cached_embed_query(self, query: str) -> np.ndarray:
        return self._call_embeddings([query])

    def embed_query(self, queries: List[str]):
        if len(queries) == 0:
            return np.array([])
        if len(queries) == 1:
            return self._cached_embed_query(queries[0])
        return self._call_embeddings(queries)

    def clear_model(self):
        return None

    def get_model_info(self) -> Dict:
        return {
            "model_name": self.model_name,
            "model_path": None,
            "device": "api",
            "embedding_dimension": self.embedding_dim,
            "max_seq_length": None,
            "preloaded": True
        }
    


class RetrievalEngine:
    def __init__(self, db_path: str = r'D:\hjf\academic-recommendation-system\backend\data\papers.db', embedder_obj: PaperEmbedding = None):
        self.model = embedder_obj
        self.db_path = db_path
        self.paper_index = None
        self.scholar_index = None
        self.embedding_dim = 1024
        self.all_vectors = None  # 存储从npy文件加载的向量
        self.conn = None
        self.cursor = None
        self._load_indexes()
        self._connect_db()
        self._load_vectors_from_npy()

    def _load_indexes(self):
        """加载FAISS索引"""
        # 加载论文索引
        paper_index_path = r'D:\hjf\academic-recommendation-system\embedded_data\paper_index.faiss'
        if os.path.exists(paper_index_path):
            try:
                self.paper_index = faiss.read_index(paper_index_path)
                print(f"Loaded existing paper index with {self.paper_index.ntotal} vectors")
            except Exception as e:
                print(f"Error loading existing paper index: {e}")
                self.paper_index = None
        
        # 加载学者索引
        scholar_index_path = r'D:\hjf\academic-recommendation-system\embedded_data\scholar_index.faiss'
        if os.path.exists(scholar_index_path):
            try:
                self.scholar_index = faiss.read_index(scholar_index_path)
                print(f"Loaded existing scholar index with {self.scholar_index.ntotal} vectors")
            except Exception as e:
                print(f"Error loading existing scholar index: {e}")
                self.scholar_index = None

    def _connect_db(self):
        """连接数据库"""
        try:
            self.conn = sqlite3.connect(self.db_path)
            self.cursor = self.conn.cursor()
            print(f"Successfully connected to database: {self.db_path}")
        except Exception as e:
            print(f"Error connecting to database: {e}")
            raise

    def search_papers(self, query: str, top_k: int = 10):
        """搜索论文"""
        if not self.model or not self.paper_index:
            print("Error: Model or index not initialized")
            return pd.DataFrame(), {}
        
        # 嵌入查询
        query_vector = self.model.embed_query([query])
        if len(query_vector) == 0:
            print("Error: Failed to embed query")
            return pd.DataFrame(), {}
        
        # 搜索
        distances, indices = self.paper_index.search(query_vector, top_k)
        
        # 处理结果
        results = []
        for i, (dist, idx) in enumerate(zip(distances[0], indices[0])):
            # 从数据库获取论文信息
            self.cursor.execute("SELECT paper_id, title, keywords, publish_time, venue FROM papers WHERE vector_id = ?", (idx,))
            paper = self.cursor.fetchone()
            if paper:
                paper_id, title, keywords, publish_time, venue = paper
                similarity = 1 / (1 + dist)  # 转换距离为相似度
                results.append((paper_id, similarity))
        
        return self.parse_results(results)

    def search_scholars(self, query: str, top_k: int = 10):
        """搜索学者"""
        if not self.model or not self.scholar_index:
            print("Error: Model or index not initialized")
            return pd.DataFrame(), {}
        
        # 嵌入查询
        query_vector = self.model.embed_query([query])
        if len(query_vector) == 0:
            print("Error: Failed to embed query")
            return pd.DataFrame(), {}
        
        # 搜索
        distances, indices = self.scholar_index.search(query_vector, top_k)
        
        # 处理结果
        results = []
        for i, (dist, idx) in enumerate(zip(distances[0], indices[0])):
            # 从数据库获取学者信息
            self.cursor.execute("SELECT scholar_id, name, department, paper_count FROM scholars WHERE vector_id = ?", (idx,))
            scholar = self.cursor.fetchone()
            if scholar:
                scholar_id, name, department, paper_count = scholar
                similarity = 1 / (1 + dist)  # 转换距离为相似度
                results.append((scholar_id, name, department, paper_count, similarity))
        
        # 转换为DataFrame
        df = pd.DataFrame(results, columns=['scholar_id', 'name', 'department', 'paper_count', 'similarity'])
        return df

    def parse_results(self, results: List[Tuple[str, float]]) -> Tuple[pd.DataFrame, Dict[str, List[dict]]]:
        """解析结果"""
        output_df_list = []
        output_author_paper_map = {}
        
        if not results:
            print("⚠️ 结果列表为空")
            return pd.DataFrame(), {}
        
        for paper_id, similarity in results:
            if not paper_id or similarity is None:
                continue
                
            # 从数据库获取论文信息
            self.cursor.execute("SELECT title, keywords, publish_time, venue FROM papers WHERE paper_id = ?", (paper_id,))
            paper = self.cursor.fetchone()
            if not paper:
                continue
                
            title, keywords, publish_time, venue = paper
            
            # 获取作者信息
            self.cursor.execute("SELECT s.scholar_id, s.name FROM paper_authors pa JOIN scholars s ON pa.scholar_id = s.scholar_id WHERE pa.paper_id = ?", (paper_id,))
            authors = self.cursor.fetchall()
            
            author_names = [author[1] for author in authors]
            authors_str = ", ".join(author_names) if author_names else ""
            
            output_df_list.append({
                'paper_id': paper_id,
                'title': title,
                'authors': authors_str,
                'keywords': keywords,
                'publish_time': publish_time,
                'venue': venue,
                'similarity': similarity
            })
            
            # 更新作者映射
            for author in authors:
                scholar_id, author_name = author
                if author_name not in output_author_paper_map:
                    output_author_paper_map[author_name] = []
                output_author_paper_map[author_name].append({
                    'paper_id': paper_id,
                    'title': title,
                    'score': similarity,
                    'venue': venue,
                    'publish_time': publish_time
                })
        
        return pd.DataFrame(output_df_list), output_author_paper_map

    def close(self):
        """关闭数据库连接"""
        if self.conn:
            try:
                self.conn.close()
                print("Database connection closed")
            except Exception as e:
                print(f"Error closing database connection: {e}")
            finally:
                self.conn = None
                self.cursor = None
        
        # 释放向量资源
        if self.all_vectors is not None:
            self.all_vectors = None
            print("Vector resources released")


def format_embedding_paper_string(paper_data: Dict[str, str]) -> str:
    """格式化论文字符串"""
    fields = ["title", "keywords", "paper journal/conference name", "paper subject"]
    parts = []
    
    for field in fields:
        value = paper_data.get(field, '').strip()
        if value:
            parts.append(value)
    
    return " ".join(parts) if parts else "无内容"

class QueryEmbeddingProcessor:
    """查询嵌入处理器"""
    def __init__(self, embedder: PaperEmbedding):
        self.embedder = embedder
    
    def embed_query(self, query: str):
        """嵌入单个查询"""
        return self.embedder.embed_query([query])

def main_retrieval_example():
    """检索示例主函数"""
    embedder = PaperEmbedding(use_gpu=True)
    engine = RetrievalEngine(embedder_obj=embedder)
    
    # 示例查询
    queries = ["深度学习", "自然语言处理", "计算机视觉"]
    
    print("=" * 60)
    print("🎯 检索示例")
    print("=" * 60)
    
    for query in queries:
        print(f"\n🔍 查询: {query}")
        print("-" * 60)
        
        # 搜索论文
        papers_df, author_map = engine.search_papers(query, top_k=5)
        if not papers_df.empty:
            print("📚 相关论文:")
            print(papers_df[['title', 'authors', 'similarity']].head())
        
        # 搜索学者
        scholars_df = engine.search_scholars(query, top_k=5)
        if not scholars_df.empty:
            print("\n👨‍🎓 相关学者:")
            print(scholars_df[['name', 'department', 'paper_count', 'similarity']].head())
    
    # 关闭连接
    engine.close()
    print("\n" + "=" * 60)
    print("✅ 检索示例完成！")
    print("=" * 60)

if __name__ == "__main__":
    # 运行检索示例
    main_retrieval_example()
    # main_query_example()