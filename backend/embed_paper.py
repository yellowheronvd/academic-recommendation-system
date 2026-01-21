import torch
import numpy as np
import dashscope
import json
from collections import deque
from sentence_transformers import SentenceTransformer
import os
import pickle
import warnings
import time
import traceback
from typing import Dict, List, Tuple
import pandas as pd
from functools import lru_cache
from pymilvus import Collection, FieldSchema, CollectionSchema, DataType, connections, utility
from dotenv import load_dotenv
from pathlib import Path
from openai import OpenAI
load_dotenv()
dashscope.base_http_api_url = 'https://dashscope.aliyuncs.com/api/v1'
dashscope.api_key = os.getenv("embedding_API_KEY")
if not dashscope.api_key:
    raise ValueError("embedding_API_KEY environment variable is not set")

# 初始化OpenAI客户端用于Batch接口
openai_client = OpenAI(
    api_key=os.getenv("embedding_API_KEY"),
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
)
from preprocess.dataloader import load_paper_data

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
    def __init__(self, batch_mode: bool = False, batch_size: int = 100):
        self.model_name = "text-embedding-v4"
        self.embedding_dim = 1024
        self.batch_mode = batch_mode
        self.batch_size = batch_size
        self.batch_output_dir = "batch_output"
        os.makedirs(self.batch_output_dir, exist_ok=True)
        
        # 添加 API 调用频率限制
        self.api_call_times = deque(maxlen=50)  # 存储最近 50 次调用的时间
        self.minute_window = 60  # 1 分钟窗口

    def _call_embeddings(self, inputs: List[str]) -> np.ndarray:
        if not inputs:
            return np.zeros((0, self.embedding_dim), dtype=np.float32)
        
        # 限制 API 调用频率：每分钟最多 50 次
        current_time = time.time()
        # 移除 1 分钟前的调用记录
        while self.api_call_times and current_time - self.api_call_times[0] > self.minute_window:
            self.api_call_times.popleft()
        
        # 如果已经达到限制，等待直到可以调用
        if len(self.api_call_times) >= 50:
            wait_time = self.minute_window - (current_time - self.api_call_times[0])
            if wait_time > 0:
                print(f"API 调用频率限制，等待 {wait_time:.2f} 秒")
                time.sleep(wait_time)
            # 再次清理过期记录
            current_time = time.time()
            while self.api_call_times and current_time - self.api_call_times[0] > self.minute_window:
                self.api_call_times.popleft()
        
        # 记录本次调用时间
        self.api_call_times.append(time.time())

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
            return np.array([])
        if self.batch_mode:
            return self._call_embeddings_batch(documents)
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
            "preloaded": True,
            "batch_mode": self.batch_mode
        }

    def _force_memory_cleanup(self):
        import gc
        gc.collect()

    def _generate_batch_file(self, inputs: List[str], file_name: str) -> str:
        """生成Batch任务的JSONL文件"""
        file_path = os.path.join(self.batch_output_dir, file_name)
        with open(file_path, 'w', encoding='utf-8') as f:
            for i, text in enumerate(inputs):
                item = {
                    "custom_id": f"item_{i}",
                    "method": "POST",
                    "url": "/v1/embeddings",
                    "body": {
                        "model": self.model_name,
                        "input": text
                    }
                }
                f.write(json.dumps(item, ensure_ascii=False) + '\n')
        return file_path

    def _upload_file(self, file_path: str) -> str:
        """上传文件到OpenAI"""
        print(f"正在上传文件: {file_path}")
        file_object = openai_client.files.create(
            file=Path(file_path),
            purpose="batch"
        )
        print(f"文件上传成功，文件ID: {file_object.id}")
        return file_object.id

    def _create_batch_job(self, input_file_id: str) -> str:
        """创建Batch任务"""
        print(f"正在创建Batch任务")
        batch = openai_client.batches.create(
            input_file_id=input_file_id,
            endpoint="/v1/embeddings",
            completion_window="24h"
        )
        print(f"Batch任务创建成功，任务ID: {batch.id}")
        return batch.id

    def _check_batch_status(self, batch_id: str) -> str:
        """检查Batch任务状态"""
        batch = openai_client.batches.retrieve(batch_id=batch_id)
        return batch.status

    def _get_batch_results(self, batch_id: str) -> List[Dict]:
        """获取Batch任务结果"""
        batch = openai_client.batches.retrieve(batch_id=batch_id)
        if batch.output_file_id:
            print(f"正在获取Batch任务结果，输出文件ID: {batch.output_file_id}")
            # 获取输出文件内容
            output = openai_client.files.content(batch.output_file_id)
            output_content = output.text
            
            # 解析结果
            results = []
            for line in output_content.strip().split('\n'):
                if line:
                    item = json.loads(line)
                    results.append(item)
            return results
        return []

    def _call_embeddings_batch(self, inputs: List[str]) -> np.ndarray:
        """使用Batch接口调用嵌入"""
        if not inputs:
            return np.zeros((0, self.embedding_dim), dtype=np.float32)
        
        # 生成文件名
        timestamp = int(time.time())
        file_name = f"batch_embeddings_{timestamp}.jsonl"
        
        # 生成JSONL文件
        file_path = self._generate_batch_file(inputs, file_name)
        
        try:
            # 上传文件
            try:
                file_id = self._upload_file(file_path)
            except Exception as e:
                print(f"❌ 文件上传失败: {e}")
                return np.zeros((0, self.embedding_dim), dtype=np.float32)
            
            # 创建Batch任务
            try:
                batch_id = self._create_batch_job(file_id)
            except Exception as e:
                print(f"❌ 创建Batch任务失败: {e}")
                return np.zeros((0, self.embedding_dim), dtype=np.float32)
            
            # 等待任务完成
            print(f"等待Batch任务完成...")
            try:
                max_wait_time = 24 * 60 * 60  # 最大等待时间24小时
                start_time = time.time()
                while True:
                    status = self._check_batch_status(batch_id)
                    print(f"Batch任务状态: {status}")
                    if status in ["completed", "failed", "cancelled"]:
                        break
                    if time.time() - start_time > max_wait_time:
                        print("❌ Batch任务超时")
                        break
                    time.sleep(30)  # 每30秒检查一次
            except Exception as e:
                print(f"❌ 检查Batch任务状态失败: {e}")
                return np.zeros((0, self.embedding_dim), dtype=np.float32)
            
            # 获取结果
            try:
                results = self._get_batch_results(batch_id)
            except Exception as e:
                print(f"❌ 获取Batch任务结果失败: {e}")
                return np.zeros((0, self.embedding_dim), dtype=np.float32)
            
            # 处理结果
            embeddings = []
            for result in results:
                if result.get("status") == "completed":
                    embedding = result.get("response", {}).get("body", {}).get("data", [{}])[0].get("embedding")
                    if embedding:
                        embeddings.append(embedding)
                else:
                    print(f"⚠️  处理项失败: {result.get('custom_id')}, 错误: {result.get('error', {}).get('message')}")
            
            if not embeddings:
                print("⚠️  未获取到有效的嵌入结果")
                return np.zeros((0, self.embedding_dim), dtype=np.float32)
            
            return np.array(embeddings, dtype=np.float32)
        finally:
            # 清理临时文件
            if os.path.exists(file_path):
                try:
                    os.remove(file_path)
                except Exception as e:
                    print(f"⚠️  清理临时文件失败: {e}")


class RetrievalEngine:
    def __init__(self, collection_name: str = 'paper_embeddings', embedder_obj: PaperEmbedding = None, if_clear: bool = True, milvus_host: str = 'localhost', milvus_port: str = '19530'):
        self.model = embedder_obj
        self.collection_name = collection_name
        self.if_clear = if_clear
        self.milvus_host = milvus_host
        self.milvus_port = milvus_port
        
        # 使用 text-embedding-v4 的嵌入维度是1024
        self.embedding_dim = 1024
        
        # 连接Milvus
        self.connect_to_milvus()
        
        # 初始化集合
        self.collection = None
        self.init_collection()

    def connect_to_milvus(self):
        """连接到Milvus数据库"""
        try:
            connections.connect(host=self.milvus_host, port=self.milvus_port)
            print(f"✅ 连接到Milvus服务器: {self.milvus_host}:{self.milvus_port}")
            # 检查连接是否成功
            if not connections.has_connection('default'):
                raise Exception("Milvus connection failed")
        except Exception as e:
            print(f"❌ 连接Milvus失败: {e}")
            raise

    def init_collection(self):
        """初始化Milvus集合"""
        # 检查集合是否存在
        if utility.has_collection(self.collection_name):
            print(f"📂 加载现有集合: {self.collection_name}")
            self.collection = Collection(self.collection_name)
        else:
            print(f"🆕 创建新集合: {self.collection_name}")
            # 定义集合模式
            fields = [
                FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
                FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=self.embedding_dim),
                FieldSchema(name="doc_id", dtype=DataType.VARCHAR, max_length=65535),
                FieldSchema(name="title", dtype=DataType.VARCHAR, max_length=65535),
                FieldSchema(name="author", dtype=DataType.VARCHAR, max_length=65535)
            ]
            
            schema = CollectionSchema(fields, description="论文嵌入集合")
            
            # 创建集合
            self.collection = Collection(self.collection_name, schema)
            
            # 创建索引
            index_params = {
                "index_type": "IVF_FLAT",
                "metric_type": "COSINE",
                "params": {"nlist": 1024}
            }
            self.collection.create_index(field_name="embedding", index_params=index_params)
            print("✅ Milvus索引创建完成")

    def build_index(self, documents: Dict[str, str], batch_size: int = 10):
        """构建索引 - 使用Milvus"""
        print("🔨 开始构建Milvus索引...")
        documents_list = list(documents.items())
        total_docs = len(documents_list)
        
        if total_docs == 0:
            print("❌ 没有文档可处理")
            return
        
        print(f"📊 总文档数: {total_docs}")
        print(f"🎯 使用批处理大小: {batch_size}")
        
        # 确保集合已加载
        self.collection.load()
        
        progress_bar = tqdm(total=total_docs, desc="构建Milvus索引")
        processed_count = 0
        
        for i in range(0, total_docs, batch_size):
            batch_docs = documents_list[i:i+batch_size]
            
            try:
                # 提取文档ID和文本
                doc_ids = []
                batch_texts = []
                
                for doc_id, doc_text in batch_docs:
                    doc_ids.append(doc_id)
                    batch_texts.append(doc_text)
                
                # 嵌入文档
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
                    
                    # 分解doc_id获取作者和标题信息
                    authors = []
                    titles = []
                    
                    for doc_id in doc_ids:
                        parts = doc_id.split('@@@')
                        if len(parts) >= 3:
                            first_author = parts[0]
                            last_author = parts[1]
                            title = parts[2]
                            author_info = f"{first_author}, {last_author}"
                        else:
                            author_info = "Unknown Author"
                            title = doc_id
                        authors.append(author_info)
                        titles.append(title)
                    
                    # 准备插入数据
                    entities = [
                        batch_embeddings.astype('float32').tolist(),  # embeddings
                        doc_ids,  # doc_id
                        titles,   # title
                        authors   # author
                    ]
                    
                    # 插入到Milvus
                    insert_result = self.collection.insert(entities)
                    
                    processed_count += len(batch_docs)
                    progress_bar.update(len(batch_docs))
                
                # 定期刷新和清理
                if processed_count % 1000 == 0:
                    self.collection.flush()
                    cleanup_fn = getattr(self.model, "_force_memory_cleanup", None)
                    if callable(cleanup_fn):
                        cleanup_fn()
                    print(f"💾 已保存检查点: {processed_count}/{total_docs}")
                    
            except Exception as e:
                print(f"❌ 处理批次 {i} 失败: {e}")
                traceback.print_exc()
                continue
        
        progress_bar.close()
        
        # 刷新并创建索引
        self.collection.flush()
        print(f"✅ Milvus索引构建完成，共处理 {processed_count} 个文档")
        
        # 重新创建索引以优化性能
        if not self.collection.has_index():
            index_params = {
                "index_type": "IVF_FLAT",
                "metric_type": "COSINE",
                "params": {"nlist": 1024}
            }
            self.collection.create_index(field_name="embedding", index_params=index_params)
        
        # 加载集合用于搜索
        self.collection.load()
        
        if self.if_clear:
            self._clear()

    def search(self, query: str, top_k=50, sim_lower_bound=0.4) -> List[Tuple[str, float]]:
        """使用Milvus进行最近邻搜索"""
        try:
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
            
            # 搜索参数
            search_params = {
                "metric_type": "COSINE",
                "params": {"nprobe": 10}
            }
            
            # 在Milvus中执行搜索
            results = self.collection.search(
                data=query_embedding.astype('float32').tolist(),
                anns_field="embedding",
                param=search_params,
                limit=top_k * 2,  # 搜索更多结果以便过滤
                expr=None,
                output_fields=["doc_id", "title", "author"]
            )
            
            # 处理结果
            processed_results = []
            for hits in results:
                for hit in hits:
                    doc_id = hit.entity.get('doc_id')
                    title = hit.entity.get('title')
                    author = hit.entity.get('author')
                    distance = hit.distance
                    
                    # 计算相似度（从距离转换）
                    similarity = 1 - distance  # 对于COSINE距离，相似度 = 1 - 距离
                    
                    if similarity >= sim_lower_bound:
                        processed_results.append((doc_id, similarity))
            
            # 排序并限制数量
            processed_results = sorted(processed_results, key=lambda x: x[1], reverse=True)[:top_k]
            
            print(f"✅ 搜索完成，返回 {len(processed_results)} 个结果")
            
            if self.if_clear:
                self._clear()
                
            return processed_results
            
        except Exception as e:
            print(f"❌ search 错误: {e}")
            traceback.print_exc()
            self._clear()
            return []

    def search_by_paper(self, papers: List[Dict[str, str]], top_k=50, sim_lower_bound=0.3) -> List[Tuple[str, float]]:
        """通过论文搜索相似论文 - 使用Milvus"""
        try:
            print(f"🔍 搜索 {len(papers)} 篇论文的相似论文...")
            
            # 获取查询嵌入
            query_embeddings = self.model.embed_query_papers(papers)
            if query_embeddings is None or len(query_embeddings) == 0:
                print("❌ 查询嵌入为空")
                return []
            
            # 调整维度
            if query_embeddings.shape[1] != self.embedding_dim:
                print(f"🔄 调整查询维度: {query_embeddings.shape[1]} -> {self.embedding_dim}")
                if query_embeddings.shape[1] > self.embedding_dim:
                    query_embeddings = query_embeddings[:, :self.embedding_dim]
                else:
                    padded = np.zeros((len(query_embeddings), self.embedding_dim))
                    padded[:, :query_embeddings.shape[1]] = query_embeddings
                    query_embeddings = padded
            
            # 搜索参数
            search_params = {
                "metric_type": "COSINE",
                "params": {"nprobe": 10}
            }
            
            # 在Milvus中执行搜索
            results = self.collection.search(
                data=query_embeddings.astype('float32').tolist(),
                anns_field="embedding",
                param=search_params,
                limit=top_k * 2,
                expr=None,
                output_fields=["doc_id", "title", "author"]
            )
            
            # 聚合结果
            all_results = {}
            for query_idx, hits in enumerate(results):
                for hit in hits:
                    doc_id = hit.entity.get('doc_id')
                    distance = hit.distance
                    
                    # 计算相似度
                    similarity = 1 - distance
                    
                    if similarity >= sim_lower_bound:
                        if doc_id not in all_results or similarity > all_results[doc_id]:
                            all_results[doc_id] = similarity
            
            # 排序返回
            final_results = sorted(all_results.items(), key=lambda x: x[1], reverse=True)[:top_k]
            print(f"✅ 论文搜索完成，返回 {len(final_results)} 个结果")
            
            if self.if_clear:
                self._clear()
                
            return final_results
            
        except Exception as e:
            print(f"❌ search_by_paper 错误: {e}")
            traceback.print_exc()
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


def main_embed_paper(collection_name='paper_embeddings', batch_mode: bool = False):
    """主函数 - 使用Milvus进行论文嵌入"""
    print("=" * 60)
    print("🎯 Milvus论文嵌入系统")
    print("=" * 60)
    
    # 使用dashscope嵌入模型
    embedder = PaperEmbedding(batch_mode=batch_mode)
    
    # 显示模型信息
    info = embedder.get_model_info()
    print("\n📋 模型信息:")
    for k, v in info.items():
        print(f"  {k}: {v}")
    
    # 创建输出目录
    os.makedirs('embedded_data', exist_ok=True)
    
    # 初始化检索引擎
    engine = RetrievalEngine(
        collection_name=collection_name,
        embedder_obj=embedder,
        if_clear=True
    )
    
    # 加载数据
    root_dir = os.path.dirname(os.path.abspath(__file__))
    data_file = os.path.join(root_dir, "data/2000-2024论文数据 20250214.xlsx")
    
    print(f"\n📂 加载论文数据: {data_file}")
    paper_data_map, author_paper_map, author_data_map = load_paper_data(data_file)
    
    print(f"📊 开始构建Milvus索引，文档数量: {len(paper_data_map)}")
    
    # 构建索引
    engine.build_index(
        {k: format_embedding_paper_string(v) for k, v in paper_data_map.items()},
        batch_size=100
    )
    
    # 保存支持数据
    support_file = os.path.join('embedded_data', 'embedding_support_data.pkl')
    with open(support_file, 'wb') as f:
        pickle.dump({
            'paper_data_map': paper_data_map,
            'author_paper_map': author_paper_map,
            'author_data_map': author_data_map
        }, f)
    
    print("\n" + "=" * 60)
    print("✅ Milvus论文嵌入系统完成！")
    print("=" * 60)


def test_embedding():
    """测试嵌入功能"""
    print("=" * 60)
    print("🧪 测试嵌入功能")
    print("=" * 60)
    
    # 测试文本
    test_texts = [
        "This is a test sentence for embedding",
        "Another test sentence to check embedding quality",
        "Testing API rate limiting functionality"
    ]
    
    # 测试实时模式
    print("\n1. 测试实时模式:")
    realtime_embedder = PaperEmbedding(batch_mode=False)
    start_time = time.time()
    realtime_embeddings = realtime_embedder.embed_paper(test_texts)
    end_time = time.time()
    print(f"   实时模式嵌入结果形状: {realtime_embeddings.shape}")
    print(f"   实时模式执行时间: {end_time - start_time:.2f} 秒")
    
    # 测试Batch模式（仅展示，不会实际执行完整任务）
    print("\n2. 测试Batch模式:")
    batch_embedder = PaperEmbedding(batch_mode=True)
    print("   Batch模式已初始化")
    print("   要实际运行Batch模式，请使用命令: python embed_paper.py --batch")
    
    print("\n✅ 嵌入功能测试完成！")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Milvus论文嵌入系统")
    parser.add_argument('--collection', type=str, default='paper_embeddings', help='Milvus集合名称')
    parser.add_argument('--batch', action='store_true', help='使用Batch模式进行嵌入')
    parser.add_argument('--test', action='store_true', help='运行嵌入功能测试')
    args = parser.parse_args()
    
    if args.test:
        test_embedding()
    else:
        main_embed_paper(collection_name=args.collection, batch_mode=args.batch)
