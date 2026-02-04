import numpy as np
import dashscope
import os
import warnings
import time
import threading
import sqlite3
from typing import Dict, List, Tuple
import pandas as pd
from functools import lru_cache
from dotenv import load_dotenv
from academic_paper_search import serialize_f32
from academic_paper_search import paper_search
from academic_author_search import author_search
load_dotenv()
dashscope.base_http_api_url = 'https://dashscope.aliyuncs.com/api/v1'
dashscope.api_key = os.getenv("embedding_API_KEY")
if not dashscope.api_key:
    raise ValueError("embedding_API_KEY environment variable is not set")

class PaperEmbedding:
    """使用 dashscope TextEmbedding 的轻量嵌入器（text-embedding-v4，1024维）。"""
    def __init__(self, use_gpu: bool = True, model_path: str = None):
        self.model_name = "text-embedding-v4"
        self.embedding_dim = 1024

    def _call_embeddings(self, inputs: List[str]) -> np.ndarray:
        if not inputs:
            return np.zeros((0, self.embedding_dim), dtype=np.float32)
        resp = None
        try:
            resp = dashscope.TextEmbedding.call(
                model=self.model_name,
                input=inputs,
                dimension=self.embedding_dim
            )
        except Exception:
            resp = None

        embs = []
        try:
            out_items = resp.output.get('embeddings', []) if resp is not None else []
        except Exception:
            out_items = []

        for item in out_items:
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
    def __init__(self, db_path: str = r'd:\hjf\academic-recommendation-system\backend\data\papers.db', embedder_obj: PaperEmbedding = None):
        self.model = embedder_obj
        self.db_path = db_path
        self.embedding_dim = 1024
        self.conn = None
        self.cursor = None
        self._connect_db()

    def _connect_db(self):
        """连接数据库"""
        try:
            self.conn = sqlite3.connect(self.db_path)
            self.cursor = self.conn.cursor()
            print(f"Successfully connected to database: {self.db_path}")
            
            # 尝试加载sqlite-vec扩展
            try:
                self.cursor.execute("SELECT load_extension('vector0')")
                print("Successfully loaded sqlite-vec extension")
            except Exception as e:
                print(f"Warning: Failed to load sqlite-vec extension: {e}")
                print("Please ensure sqlite-vec is installed and available")
        except Exception as e:
            print(f"Error connecting to database: {e}")
            raise

    def search_papers(self, query: str, top_k: int = 10):
        """搜索论文"""
        if not self.model:
            print("Error: Model not initialized")
            return pd.DataFrame(), {}
        
        # 嵌入查询
        query_vector = self.model.embed_query([query])
        if query_vector is None or len(query_vector) == 0:
            print("Error: Failed to embed query")
            return pd.DataFrame(), {}

        # 确保 query_vector 为一维 numpy 数组
        qv = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        try:
            search_results = paper_search(r"D:\hjf\academic-recommendation-system\backend\data\papers.db", qv.tolist(), top_k=top_k, test_mode=False)
            # 转换为 DataFrame
            columns = ['paper_id', 'title', 'keywords', 'publish_time', 'venue','authors', 'similarity']
            df = pd.DataFrame(search_results, columns=columns)
            # 按 similarity 排序并返回 top_k
            if 'similarity' in df.columns and df['similarity'].notnull().any():
                df = df.sort_values('similarity', ascending=False).reset_index(drop=True)
            return df.head(top_k), {}
        except Exception as e:
            print(f"Error during fallback vector search: {e}")
            return pd.DataFrame(), {}

    def search_scholars(self, scholar_ID: str, top_k: int = 10):
        """搜索学者"""
        try:
            search_results = author_search(scholar_id=scholar_ID, top_k=top_k, test_mode=False)
            # 转换为 DataFrame
            columns = ['scholar_id', 'name', 'department', 'paper_count', 'similarity']
            df = pd.DataFrame(search_results, columns=columns)
            # 按 similarity 排序并返回 top_k
            if 'similarity' in df.columns and df['similarity'].notnull().any():
                df = df.sort_values('similarity', ascending=False).reset_index(drop=True)
            return df.head(top_k)
        except Exception as e:
            print(f"Error during scholar search: {e}")
            return pd.DataFrame()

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
    queries = ["深度学习"]
    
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
    time1 = time.time()
    main_retrieval_example()
    time2 = time.time()
    print(time2 - time1)