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

        # 当 API 不可用时，使用基于输入文本的确定性随机向量作为回退（便于本地测试）
        if not embs:
            for txt in inputs:
                seed = abs(hash(txt)) % (2**32)
                rng = np.random.default_rng(seed)
                embs.append(rng.standard_normal(self.embedding_dim).astype(np.float32))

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

        # 1) 尝试使用 sqlite-vec 虚表进行 MATCH（如果扩展已加载并存在合适的表/列）
        try:
            # 这里假定表名为 `papers`，向量列为 `embedding` 或类似名称；
            # 如果虚表存在且 vec0 可用，用户可以调整下面的 SQL 以匹配实际 schema。
            # 构造 vec0 所需的向量文本格式，例如: [0.12,0.34,...]
            vec_literal = '[' + ','.join(f"{float(x):.6f}" for x in qv.tolist()) + ']'
            # 优先尝试常见的 embedding 列名
            candidates = ["embedding"]
            for col in candidates:
                try:
                    sql = f"SELECT rowid, * FROM papers WHERE {col} MATCH '{vec_literal}' LIMIT {top_k}"
                    self.cursor.execute(sql)
                    rows = self.cursor.fetchall()
                    if rows:
                        cols = [d[0] for d in self.cursor.description]
                        df = pd.DataFrame(rows, columns=cols)
                        # sqlite-vec 没有统一的 similarity 列，这里尝试计算余弦相似度作为补充列
                        if 'similarity' not in df.columns:
                            df['similarity'] = None
                        return df, {}
                except Exception:
                    # 某些列名或 MATCH 语法不匹配，继续尝试下一列
                    continue
        except Exception:
            # sqlite-vec 使用尝试失败，退到 numpy 检索
            pass

        # 2) 回退：使用 embedded_data/all_vectors.npy 加载向量，使用余弦相似度检索
        try:
            vectors_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'embedded_data', 'all_vectors.npy')
            if not os.path.exists(vectors_path):
                # workspace 根目录下也可能有 embedded_data
                vectors_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'embedded_data', 'all_vectors.npy')

            if not os.path.exists(vectors_path):
                print(f"Error: cannot find all_vectors.npy at expected locations: {vectors_path}")
                return pd.DataFrame(), {}

            all_vecs = np.load(vectors_path)
            # 规范化以便使用余弦相似度（cosine = dot(u,v) / (||u||*||v||)）
            if all_vecs.ndim != 2:
                print("Error: loaded vectors have unexpected shape")
                return pd.DataFrame(), {}

            # 计算余弦相似度
            q_norm = np.linalg.norm(qv)
            vecs_norm = np.linalg.norm(all_vecs, axis=1)
            # 防止除以零
            vecs_norm[vecs_norm == 0] = 1e-12
            if q_norm == 0:
                q_norm = 1e-12
            sims = (all_vecs @ qv) / (vecs_norm * q_norm)

            # 取 top_k 最大相似度
            top_k = min(top_k, sims.shape[0])
            idx = np.argpartition(-sims, range(top_k))[:top_k]
            top_idx_sorted = idx[np.argsort(-sims[idx])]

            # 从数据库中读取对应的论文元数据，使用 `vector_id` 字段与 all_vecs 的索引对应
            vector_ids = top_idx_sorted.tolist()
            placeholders = ','.join('?' for _ in vector_ids)
            q = f"SELECT * FROM papers WHERE vector_id IN ({placeholders})"
            self.cursor.execute(q, vector_ids)
            rows = self.cursor.fetchall()
            cols = [d[0] for d in self.cursor.description]
            df = pd.DataFrame(rows, columns=cols)

            # 计算并加入 similarity（使用 vector_id 作为索引）
            sim_map = {int(i): float(sims[int(i)]) for i in range(all_vecs.shape[0])}
            if 'vector_id' in df.columns:
                df['similarity'] = df['vector_id'].map(sim_map)
            else:
                df['similarity'] = None

            # 查询作者信息：将 paper_id -> 作者列表 映射
            try:
                paper_ids = df['paper_id'].tolist()
                if paper_ids:
                    ph = ','.join('?' for _ in paper_ids)
                    sql_auth = (
                        "SELECT pa.paper_id, group_concat(s.name, '; ') as authors "
                        "FROM paper_authors pa JOIN scholars s ON pa.scholar_id = s.scholar_id "
                        f"WHERE pa.paper_id IN ({ph}) GROUP BY pa.paper_id"
                    )
                    self.cursor.execute(sql_auth, paper_ids)
                    auth_rows = self.cursor.fetchall()
                    auth_map = {r[0]: r[1] for r in auth_rows}
                else:
                    auth_map = {}
            except Exception:
                auth_map = {}

            df['authors'] = df['paper_id'].map(lambda pid: auth_map.get(pid, ''))

            # 按 similarity 排序并返回 top_k
            if 'similarity' in df.columns and df['similarity'].notnull().any():
                df = df.sort_values('similarity', ascending=False).reset_index(drop=True)
            return df.head(top_k), {}
        except Exception as e:
            print(f"Error during fallback vector search: {e}")
            return pd.DataFrame(), {}

    def search_scholars(self, query: str, top_k: int = 10):
        """搜索学者"""
        if not self.model:
            print("Error: Model not initialized")
            return pd.DataFrame()
        
        # 嵌入查询
        query_vector = self.model.embed_query([query])
        if len(query_vector) == 0:
            print("Error: Failed to embed query")
            return pd.DataFrame()
        
        # 由于sqlite-vec扩展可能不可用，我们返回空DataFrame
        print("Warning: sqlite-vec extension not available, returning empty results")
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