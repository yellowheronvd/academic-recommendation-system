import numpy as np
import dashscope
import os
import pickle
import warnings
import time
import threading
from typing import Dict, List, Tuple
import pandas as pd
from functools import lru_cache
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
# 兼容 Batch 操作的基准 URL（与 OpenAI 兼容的 dashscope 接口）
COMPAT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
import requests
from preprocess.dataloader import load_paper_data

# 忽略 tqdm 警告
try:
    from tqdm import TqdmWarning
    warnings.filterwarnings("ignore", category=TqdmWarning)
except ImportError:
    pass

# 使用标准tqdm
from tqdm import tqdm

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

    def embed_query_papers(self, queries: List[Dict[str, str]]):
        if len(queries) == 0:
            return np.array([])
        texts = [format_embedding_paper_string(q) for q in queries]
        return self._call_embeddings(texts)

    def embed_paper(self, documents: List[str]):
        if len(documents) == 0:
            return None
        return self._call_embeddings(documents)

    def create_batch_embedding(self, documents: Dict[str, str], output_dir: str = 'batch_output'):
        """使用阿里云Batch接口批量创建嵌入"""
        print("🔨 开始Batch批量嵌入任务...")
        
        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)
        
        # 阿里云Batch接口单次最大数量为10
        MAX_BATCH_SIZE = 10
        
        # 将文档分批处理
        documents_list = list(documents.items())
        total_docs = len(documents_list)
        all_embeddings = {}
        
        print(f"� 总文档数: {total_docs}")
        print(f"🎯 每批处理: {MAX_BATCH_SIZE} 个文档")
        
        # 分批处理
        for batch_idx in range(0, total_docs, MAX_BATCH_SIZE):
            batch_docs = documents_list[batch_idx:batch_idx+MAX_BATCH_SIZE]
            batch_size = len(batch_docs)
            print(f"\n🔄 处理批次 {batch_idx//MAX_BATCH_SIZE + 1}: {batch_size} 个文档")
            
            # 准备JSONL文件
            batch_jsonl_file = os.path.join(output_dir, f'batch_embeddings_{batch_idx}.jsonl')
            with open(batch_jsonl_file, 'w', encoding='utf-8') as f:
                for doc_id, text in batch_docs:
                    # 构建请求
                    request = {
                        "custom_id": doc_id,
                        "method": "POST",
                        "url": "/v1/embeddings",
                        "body": {
                            "model": "text-embedding-v4",
                            "input": text,
                            "dimensions": self.embedding_dim
                        }
                    }
                    import json
                    f.write(json.dumps(request, ensure_ascii=False) + '\n')
            
            print(f"📁 生成Batch请求文件: {batch_jsonl_file}")
            
            # 上传文件
            def upload_file(file_path):
                print(f"正在上传包含请求信息的JSONL文件...")
                file_object = openai_client.files.create(
                    file=Path(file_path),
                    purpose="batch"
                )
                print(f"文件上传成功。得到文件ID: {file_object.id}")
                return file_object.id
            
            file_id = upload_file(batch_jsonl_file)
            
            # 创建Batch任务（使用 HTTP 请求替代缺失的 client.batches 接口）
            def create_batch_job(input_file_id):
                print(f"正在基于文件ID，创建Batch任务...")
                url = f"{COMPAT_BASE_URL}/batches"
                headers = {
                    "Authorization": f"Bearer {os.getenv('embedding_API_KEY')}",
                    "Content-Type": "application/json"
                }
                payload = {
                    "input_file_id": input_file_id,
                    "endpoint": "/v1/embeddings",
                    "completion_window": "24h"
                }
                resp = requests.post(url, headers=headers, json=payload)
                try:
                    resp.raise_for_status()
                except Exception as e:
                    print(f"❌ 创建 Batch 任务失败: {e} - {resp.text}")
                    raise
                data = resp.json()
                batch_id = data.get("id")
                print(f"Batch任务创建完成。得到Batch任务ID: {batch_id}")
                return batch_id

            batch_id = create_batch_job(file_id)

            # 检查任务状态（轮询）
            def check_job_status(batch_id):
                while True:
                    print(f"正在检查Batch任务状态...")
                    url = f"{COMPAT_BASE_URL}/batches/{batch_id}"
                    headers = {"Authorization": f"Bearer {os.getenv('embedding_API_KEY')}"}
                    resp = requests.get(url, headers=headers)
                    try:
                        resp.raise_for_status()
                    except Exception as e:
                        print(f"❌ 检查 Batch 状态失败: {e} - {resp.text}")
                        raise
                    data = resp.json()
                    status = data.get("status")
                    print(f"Batch任务状态: {status}")

                    if status in ["completed", "failed", "cancelled"]:
                        return status

                    time.sleep(60)

            status = check_job_status(batch_id)

            if status != "completed":
                print(f"❌ Batch任务失败，状态: {status}")
                continue

            # 获取输出文件ID
            def get_output_id(batch_id):
                print(f"正在获取Batch任务中执行成功请求的输出文件ID...")
                url = f"{COMPAT_BASE_URL}/batches/{batch_id}"
                headers = {"Authorization": f"Bearer {os.getenv('embedding_API_KEY')}"}
                resp = requests.get(url, headers=headers)
                resp.raise_for_status()
                data = resp.json()
                output_file_id = data.get("output_file_id") or data.get("output")
                print(f"输出文件ID: {output_file_id}")
                return output_file_id

            output_file_id = get_output_id(batch_id)
            
            # 下载并处理结果
            def download_output_file(file_id):
                print(f"正在下载输出文件...")
                output = openai_client.files.content(file_id)
                output_path = os.path.join(output_dir, f'output_{file_id}.jsonl')
                
                with open(output_path, 'wb') as f:
                    f.write(output.read())
                
                print(f"输出文件已保存至: {output_path}")
                return output_path
            
            output_path = download_output_file(output_file_id)
            
            # 处理结果
            with open(output_path, 'r', encoding='utf-8') as f:
                for line in f:
                    import json
                    try:
                        result = json.loads(line)
                        if 'custom_id' in result and 'response' in result:
                            doc_id = result['custom_id']
                            embedding = result['response']['data'][0]['embedding']
                            all_embeddings[doc_id] = np.array(embedding, dtype=np.float32)
                    except Exception as e:
                        print(f"❌ 处理结果行失败: {e}")
                        continue
        
        print(f"\n✅ Batch批量嵌入完成，成功处理 {len(all_embeddings)} 个文档")
        return all_embeddings if all_embeddings else None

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
    def __init__(self, index_file: str = 'faiss_index.index', embedder_obj: PaperEmbedding = None, metadata: List[str] = None):
        self.model = embedder_obj
        self.index_file = index_file
        self.metadata = metadata or []
        # 使用 text-embedding-v4 的嵌入维度是1024
        self.embedding_dim = 1024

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


class BatchEmbeddingProcessor:
    """批量嵌入处理器"""
    def __init__(self, embedder: PaperEmbedding):
        self.embedder = embedder
    
    def process_batch(self, paper_data_map: Dict[str, Dict[str, str]], output_dir: str = 'batch_output'):
        """处理批量嵌入任务"""
        print("=" * 60)
        print("🎯 批量嵌入处理系统")
        print("=" * 60)
        
        # 保存点文件路径
        checkpoint_file = os.path.join('embedded_data', 'batch_checkpoint.pkl')
        os.makedirs('embedded_data', exist_ok=True)
        
        # 检查是否存在保存点
        processed_docs = set()
        all_embeddings = {}
        
        if os.path.exists(checkpoint_file):
            print("🔍 发现保存点，加载已处理的文档...")
            with open(checkpoint_file, 'rb') as f:
                checkpoint_data = pickle.load(f)
                processed_docs = set(checkpoint_data.get('processed_docs', []))
                all_embeddings = checkpoint_data.get('embeddings', {})
            print(f"✅ 已加载 {len(processed_docs)} 个已处理文档")
        
        # 准备文档
        documents = {}
        for doc_id, paper_data in paper_data_map.items():
            if doc_id not in processed_docs:
                documents[doc_id] = format_embedding_paper_string(paper_data)
        
        total_docs = len(paper_data_map)
        remaining_docs = len(documents)
        
        print(f"📊 总文档数: {total_docs}")
        print(f"✅ 已处理文档数: {len(processed_docs)}")
        print(f"⏳ 剩余文档数: {remaining_docs}")
        
        if remaining_docs == 0:
            print("🎉 所有文档已处理完成！")
            # 保存最终结果
            embedding_file = os.path.join('embedded_data', 'paper_embeddings.pkl')
            with open(embedding_file, 'wb') as f:
                pickle.dump(all_embeddings, f)
            print(f"✅ 嵌入结果已保存至: {embedding_file}")
            print("\n" + "=" * 60)
            print("✅ 批量嵌入处理完成！")
            print("=" * 60)
            return
        
        # 使用Batch接口处理剩余文档
        batch_embeddings = self.embedder.create_batch_embedding(documents, output_dir)
        
        if batch_embeddings:
            # 合并嵌入结果
            all_embeddings.update(batch_embeddings)
            
            # 更新已处理文档集合
            processed_docs.update(batch_embeddings.keys())
            
            # 保存检查点
            checkpoint_data = {
                'processed_docs': list(processed_docs),
                'embeddings': all_embeddings,
                'last_updated': time.strftime('%Y-%m-%d %H:%M:%S')
            }
            with open(checkpoint_file, 'wb') as f:
                pickle.dump(checkpoint_data, f)
            print(f"✅ 保存点已更新，已处理 {len(processed_docs)} 个文档")
            
            # 保存嵌入结果
            embedding_file = os.path.join('embedded_data', 'paper_embeddings.pkl')
            with open(embedding_file, 'wb') as f:
                pickle.dump(all_embeddings, f)
            print(f"✅ 嵌入结果已保存至: {embedding_file}")
        
        print("\n" + "=" * 60)
        print("✅ 批量嵌入处理完成！")
        print("=" * 60)

class QueryEmbeddingProcessor:
    """查询嵌入处理器"""
    def __init__(self, embedder: PaperEmbedding):
        self.embedder = embedder
    
    def embed_query(self, query: str):
        """嵌入单个查询"""
        return self.embedder.embed_query([query])
    
    def embed_queries(self, queries: List[str], concurrent: bool = True):
        """嵌入多个查询，支持并发"""
        if concurrent:
            # 并发处理
            import concurrent.futures
            results = []
            
            with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
                future_to_query = {executor.submit(self.embed_query, q): q for q in queries}
                for future in concurrent.futures.as_completed(future_to_query):
                    try:
                        result = future.result()
                        results.append(result)
                    except Exception as e:
                        print(f"❌ 嵌入查询失败: {e}")
                        results.append(None)
            
            return results
        else:
            # 串行处理
            return [self.embed_query(q) for q in queries]


def main_batch_process():
    """批量处理主函数"""
    embedder = PaperEmbedding(use_gpu=True)
    processor = BatchEmbeddingProcessor(embedder)
    
    # 加载数据
    root_dir = os.path.dirname(os.path.abspath(__file__))
    data_file = r'D:\hjf\academic-recommendation-system\data\2000-2024论文数据 20250214.xlsx'
    
    print(f"\n📂 加载论文数据: {data_file}")
    paper_data_map, author_paper_map, author_data_map = load_paper_data(data_file)
    
    # 处理批量嵌入
    processor.process_batch(paper_data_map)
    
    # 保存支持数据
    support_file = os.path.join('embedded_data', 'embedding_support_data.pkl')
    with open(support_file, 'wb') as f:
        pickle.dump({
            'paper_data_map': paper_data_map,
            'author_paper_map': author_paper_map,
            'author_data_map': author_data_map
        }, f)

def main_batch_example():
    """批量处理示例主函数（使用示例数据）"""
    embedder = PaperEmbedding(use_gpu=True)
    processor = BatchEmbeddingProcessor(embedder)
    
    # 创建示例数据
    paper_data_map = {
        'paper1@@@Author1@@@Title1': {
            'title': '深度学习在自然语言处理中的应用',
            'keywords': '深度学习,自然语言处理,神经网络',
            'paper journal/conference name': 'ICML',
            'paper subject': '计算机科学'
        },
        'paper2@@@Author2@@@Title2': {
            'title': '计算机视觉中的目标检测技术',
            'keywords': '计算机视觉,目标检测,深度学习',
            'paper journal/conference name': 'CVPR',
            'paper subject': '计算机科学'
        },
        'paper3@@@Author3@@@Title3': {
            'title': '强化学习在游戏AI中的应用',
            'keywords': '强化学习,游戏AI,机器学习',
            'paper journal/conference name': 'NeurIPS',
            'paper subject': '计算机科学'
        },
        'paper4@@@Author4@@@Title4': {
            'title': '大语言模型的训练与优化',
            'keywords': '大语言模型,训练,优化',
            'paper journal/conference name': 'ICLR',
            'paper subject': '计算机科学'
        },
        'paper5@@@Author5@@@Title5': {
            'title': '知识图谱的构建与应用',
            'keywords': '知识图谱,构建,应用',
            'paper journal/conference name': 'AAAI',
            'paper subject': '计算机科学'
        }
    }

    print(f"📊 准备处理 {len(paper_data_map)} 条示例论文数据")
    # 处理批量嵌入
    results = processor.process_batch(paper_data_map)
    print(results)

def main_query_example():
    """查询示例主函数"""
    embedder = PaperEmbedding(use_gpu=True)
    processor = QueryEmbeddingProcessor(embedder)
    
    # 示例查询
    queries = ["深度学习", "自然语言处理", "计算机视觉"]
    
    print("=" * 60)
    print("🎯 查询嵌入示例")
    print("=" * 60)
    
    # 并发处理查询
    results = processor.embed_queries(queries, concurrent=True)
    
    print(f"✅ 嵌入完成，处理了 {len(results)} 个查询")
    for i, (query, result) in enumerate(zip(queries, results)):
        if result is not None:
            print(f"📋 查询 {i+1}: {query[:30]}... -> 嵌入维度: {result.shape}")
        else:
            print(f"❌ 查询 {i+1}: {query[:30]}... -> 嵌入失败")
    print(results)
    print("\n" + "=" * 60)
    print("✅ 查询嵌入示例完成！")
    print("=" * 60)


if __name__ == "__main__":
    # 运行批量处理
    # 运行查询示例
    main_batch_example()
    # main_query_example()