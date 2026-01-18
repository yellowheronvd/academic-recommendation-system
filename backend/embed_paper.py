import torch
import faiss
import numpy as np
import dashscope
from sentence_transformers import SentenceTransformer
import os
import pickle
import warnings
import time
import traceback
from typing import Dict, List, Tuple
import pandas as pd
from functools import lru_cache
import threading
import atexit

from preprocess.dataloader import load_paper_data
from utils.gpu_utils import wait_until_gpu_free, select_device, clear_gpu_memory

import ssl

# 忽略 tqdm 警告
try:
    from tqdm import TqdmWarning
    warnings.filterwarnings("ignore", category=TqdmWarning)
except ImportError:
    pass

# 使用标准tqdm
from tqdm import tqdm

class PaperEmbedding:
    """使用 dashscope TextEmbedding 的轻量嵌入器（text-embedding-v4，1024维）。"""
    def __init__(self, use_gpu: bool = True, model_path: str = None):
        self.model_name = "text-embedding-v4"
        self.embedding_dim = 1024

    def _call_embeddings(self, inputs: List[str]) -> np.ndarray:
        if not inputs:
            return np.zeros((0, self.embedding_dim), dtype=np.float32)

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

    def embed_query_papers(self, queries: List[Dict[str, str]]):
        if len(queries) == 0:
            return np.array([])
        texts = [format_embedding_paper_string(q) for q in queries]
        return self._call_embeddings(texts)

    def embed_paper(self, documents: List[str]):
        if len(documents) == 0:
            return None
        return self._call_embeddings(documents)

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

    def _force_memory_cleanup(self):
        import gc
        gc.collect()
    


class RetrievalEngine:
    def __init__(self, index_file: str = 'faiss_index.index', embedder_obj: PaperEmbedding = None, metadata: List[str] = None, if_clear: bool = True, lazy_init: bool = True):
        self.model = embedder_obj
        self.index_file = index_file
        self.if_clear = if_clear
        self.lazy_init = lazy_init
        
        # 使用 text-embedding-v4 的嵌入维度是1024
        self.embedding_dim = 1024
        
        # 延迟加载
        self.index = None
        self.metadata = metadata or []
        
        if not lazy_init:
            self._load_index()

    def _load_index(self):
        """加载索引"""
        if self.index is not None:
            return
            
        if os.path.exists(self.index_file):
            print("📂 加载FAISS索引...")
            try:
                self.index = faiss.read_index(self.index_file)
                actual_dim = self.index.d
                
                # 检查维度匹配
                if actual_dim != self.embedding_dim:
                    print(f"⚠️ 索引维度({actual_dim})与模型维度({self.embedding_dim})不匹配")
                    self.embedding_dim = actual_dim  # 适应现有索引
                
                print(f"✅ FAISS索引加载完成，维度: {self.embedding_dim}, 文档数: {self.index.ntotal}")
            except Exception as e:
                print(f"❌ 加载索引失败: {e}")
                self._create_empty_index()
        else:
            self._create_empty_index()

    def _create_empty_index(self):
        """创建空索引"""
        self.index = faiss.IndexFlatIP(self.embedding_dim)
        print(f"🆕 创建新索引，维度: {self.embedding_dim}")

    def build_index(self, documents: Dict[str, str], batch_size: int = 1):
        """构建索引 - 针对大模型优化"""
        print("🔨 开始构建索引...")
        documents_list = list(documents.items())
        total_docs = len(documents_list)
        
        if total_docs == 0:
            print("❌ 没有文档可处理")
            return
        
        # 确保索引存在
        if self.index is None:
            self._create_empty_index()
        
        print(f"📊 总文档数: {total_docs}")
        print(f"🎯 使用批处理大小: {batch_size}")
        
        progress_bar = tqdm(total=total_docs, desc="构建索引")
        processed_count = 0
        
        for i in range(0, total_docs, batch_size):
            batch_docs = documents_list[i:i+batch_size]
            
            try:
                # 嵌入文档
                batch_texts = [doc for _, doc in batch_docs]
                batch_embeddings = self.model.embed_paper(batch_texts)
                
                if batch_embeddings is not None:
                    # 检查维度并调整
                    if batch_embeddings.shape[1] != self.embedding_dim:
                        print(f"🔄 调整嵌入维度: {batch_embeddings.shape[1]} -> {self.embedding_dim}")
                        if batch_embeddings.shape[1] > self.embedding_dim:
                            batch_embeddings = batch_embeddings[:, :self.embedding_dim]
                        else:
                            padded = np.zeros((len(batch_embeddings), self.embedding_dim))
                            padded[:, :batch_embeddings.shape[1]] = batch_embeddings
                            batch_embeddings = padded
                    
                    # 添加到索引
                    self.index.add(batch_embeddings.astype('float32'))
                    self.metadata.extend([name for name, _ in batch_docs])
                    
                    processed_count += len(batch_docs)
                    progress_bar.update(len(batch_docs))
                
                # 定期保存和清理
                if processed_count % 20 == 0:  # 更频繁的保存
                    faiss.write_index(self.index, self.index_file)
                    cleanup_fn = getattr(self.model, "_force_memory_cleanup", None)
                    if callable(cleanup_fn):
                        cleanup_fn()
                    print(f"💾 已保存检查点: {processed_count}/{total_docs}")
                    
            except Exception as e:
                print(f"❌ 处理批次 {i} 失败: {e}")
                continue
        
        progress_bar.close()
        
        # 最终保存
        faiss.write_index(self.index, self.index_file)
        print(f"✅ 索引构建完成，共处理 {processed_count} 个文档")
        
        if self.if_clear:
            self._clear()

    def search(self, query: str, top_k=50, sim_lower_bound=0.4) -> List[Tuple[str, float]]:
        """搜索文档"""
        try:
            self._load_index()
            
            if self.index.ntotal == 0:
                print("❌ 索引为空")
                return []
            
            print(f"🔍 搜索查询: {query[:50]}...")
            
            # 获取查询嵌入
            query_embedding = self.model.embed_query([query])
            if query_embedding is None:
                return []
            
            # 调整维度
            if query_embedding.shape[1] != self.embedding_dim:
                print(f"🔄 调整查询维度: {query_embedding.shape[1]} -> {self.embedding_dim}")
                if query_embedding.shape[1] > self.embedding_dim:
                    query_embedding = query_embedding[:, :self.embedding_dim]
                else:
                    padded = np.zeros((1, self.embedding_dim))
                    padded[:, :query_embedding.shape[1]] = query_embedding
                    query_embedding = padded
            
            # 搜索
            search_k = min(top_k * 2, self.index.ntotal)
            similarities, indices = self.index.search(query_embedding.astype('float32'), search_k)
            
            # 处理结果
            results = []
            for i in range(len(indices[0])):
                idx = indices[0][i]
                sim = similarities[0][i]
                
                if (sim >= sim_lower_bound and 
                    idx < len(self.metadata) and 
                    idx >= 0):
                    results.append((self.metadata[idx], float(sim)))
            
            # 如果没有结果，降低阈值
            if len(results) == 0 and sim_lower_bound > 0:
                print(f"⚠️ 未找到相似度 >= {sim_lower_bound} 的结果，降低阈值...")
                for i in range(min(10, len(indices[0]))):  # 只取前10个
                    idx = indices[0][i]
                    sim = similarities[0][i]
                    if idx < len(self.metadata) and idx >= 0:
                        results.append((self.metadata[idx], float(sim)))
            
            # 排序并限制数量
            results = sorted(results, key=lambda x: x[1], reverse=True)[:top_k]
            
            print(f"✅ 搜索完成，返回 {len(results)} 个结果")
            
            if self.if_clear:
                self._clear()
                
            return results
            
        except Exception as e:
            print(f"❌ search 错误: {e}")
            self._clear()
            return []

    def search_by_paper(self, papers: List[Dict[str, str]], top_k=50, sim_lower_bound=0.3) -> List[Tuple[str, float]]:
        """搜索相似论文"""
        try:
            self._load_index()
            
            if self.index.ntotal == 0:
                print("❌ 索引为空")
                return []
            
            print(f"🔍 搜索 {len(papers)} 篇论文的相似论文...")
            
            # 获取查询嵌入
            query_embeddings = self.model.embed_query_papers(papers)
            if query_embeddings is None or len(query_embeddings) == 0:
                print("❌ 查询嵌入为空")
                return []
            
            # 处理每个查询
            all_results = {}
            search_k = min(top_k * 2, self.index.ntotal)
            
            for query_idx, query_embedding in enumerate(query_embeddings):
                # 调整维度
                if query_embedding.shape[0] != self.embedding_dim:
                    if query_embedding.shape[0] > self.embedding_dim:
                        query_embedding = query_embedding[:self.embedding_dim]
                    else:
                        padded = np.zeros(self.embedding_dim)
                        padded[:query_embedding.shape[0]] = query_embedding
                        query_embedding = padded
                
                try:
                    similarities, indices = self.index.search(
                        query_embedding.reshape(1, -1).astype('float32'), search_k
                    )
                    
                    # 聚合结果
                    for idx, sim in zip(indices[0], similarities[0]):
                        if (sim >= sim_lower_bound and 
                            idx < len(self.metadata) and 
                            idx >= 0):
                            doc_id = self.metadata[idx]
                            if doc_id not in all_results or sim > all_results[doc_id]:
                                all_results[doc_id] = sim
                                
                except Exception as e:
                    print(f"❌ 处理查询 {query_idx} 时出错: {e}")
                    continue
            
            # 排序返回
            results = sorted(all_results.items(), key=lambda x: x[1], reverse=True)[:top_k]
            print(f"✅ 论文搜索完成，返回 {len(results)} 个结果")
            
            if self.if_clear:
                self._clear()
                
            return results
            
        except Exception as e:
            print(f"❌ search_by_paper 错误: {e}")
            self._clear()
            return []

    def _clear(self):
        """清理内存"""
        if self.model:
            self.model.clear_model()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def parse_results(self, results: List[Tuple[str, float]]) -> Tuple[pd.DataFrame, Dict[str, List[Tuple[str, float]]]]:
        """解析结果"""
        output_df_list = []
        output_author_paper_map = {}
        
        if not results:
            print("⚠️ 结果列表为空")
            return pd.DataFrame(), {}
        
        for doc_id, similarity in results:
            if not doc_id or similarity is None:
                continue
                
            parts = doc_id.split('@@@')
            if len(parts) != 3:
                continue
                
            first_author, last_author, title = parts
            
            output_df_list.append({
                'first_author': first_author,
                'last_author': last_author,
                'title': title,
                'similarity': similarity
            })
            
            # 更新作者映射
            authors = set([first_author])
            if last_author and last_author != first_author:
                authors.add(last_author)
                
            for author in authors:
                if author not in output_author_paper_map:
                    output_author_paper_map[author] = []
                output_author_paper_map[author].append({
                    'title': title,
                    'score': similarity,
                    'doc_index': doc_id
                })
        
        return pd.DataFrame(output_df_list), output_author_paper_map


def format_embedding_paper_string(paper_data: Dict[str, str]) -> str:
    """格式化论文字符串"""
    fields = ["title", "keywords", "paper journal/conference name", "paper subject"]
    parts = []
    
    for field in fields:
        value = paper_data.get(field, '').strip()
        if value:
            parts.append(value)
    
    return " ".join(parts) if parts else "无内容"


def main_embed_paper(output_file='paper_embeddings.index'):
    """主函数 - 针对gte-Qwen2-7B-instruct优化"""
    print("=" * 60)
    print("🎯 gte-Qwen2-7B-instruct 论文嵌入系统")
    print("=" * 60)
    
    # 使用gte-Qwen2-7B-instruct模型
    embedder = PaperEmbedding(use_gpu=True)
    
    # 显示模型信息
    info = embedder.get_model_info()
    print("\n📋 模型信息:")
    for k, v in info.items():
        print(f"  {k}: {v}")
    
    # 创建输出目录
    os.makedirs('embedded_data', exist_ok=True)
    
    # 初始化检索引擎
    engine = RetrievalEngine(
        os.path.join('embedded_data', output_file),
        embedder_obj=embedder,
        if_clear=True,
        lazy_init=True
    )
    
    # 加载数据
    root_dir = os.path.dirname(os.path.abspath(__file__))
    data_file = os.path.join(root_dir, "data/2000-2024论文数据 20250214.xlsx")
    
    print(f"\n📂 加载论文数据: {data_file}")
    paper_data_map, author_paper_map, author_data_map = load_paper_data(data_file)
    
    print(f"📊 开始构建索引，文档数量: {len(paper_data_map)}")
    
    # 构建索引 - 使用单文档处理确保内存安全
    engine.build_index(
        {k: format_embedding_paper_string(v) for k, v in paper_data_map.items()},
        batch_size=1
    )
    
    # 保存支持数据
    support_file = os.path.join('embedded_data', 'embedding_support_data.pkl')
    with open(support_file, 'wb') as f:
        pickle.dump({
            'paper_data_map': paper_data_map,
            'author_paper_map': author_paper_map,
            'embedding_metadata': engine.metadata,
            'author_data_map': author_data_map
        }, f)
    
    print("\n" + "=" * 60)
    print("✅ gte-Qwen2-7B-instruct 论文嵌入系统完成！")
    print("=" * 60)


if __name__ == "__main__":
    main_embed_paper('paper_embeddings.index')