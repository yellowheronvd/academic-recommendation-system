import torch
import faiss
import numpy as np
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
from logger_config import get_logger

logger = get_logger(__name__)

import ssl

# 忽略 tqdm 警告
try:
    from tqdm import TqdmWarning
    warnings.filterwarnings("ignore", category=TqdmWarning)
except ImportError:
    pass

# 使用标准tqdm
from tqdm import tqdm

class CUDAManager:
    """统一的CUDA设备管理器"""
    def __init__(self):
        self.device = self._setup_device()
        self._setup_cuda()
    
    def _setup_device(self):
        """设置并验证CUDA设备"""
        if torch.cuda.is_available():
            device = torch.device('cuda')
            print(f"✅ CUDA 可用，使用设备: {torch.cuda.get_device_name(0)}")
            print(f"✅ CUDA 版本: {torch.version.cuda}")
            print(f"✅ 当前内存使用: {torch.cuda.memory_allocated(0) / 1024**2:.2f} MB")
            return device
        else:
            device = torch.device('cpu')
            print("❌ CUDA 不可用，使用 CPU")
            return device
    
    def _setup_cuda(self):
        """CUDA 配置"""
        if self.device.type == 'cuda':
            # 设置 CUDA 优化选项
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.deterministic = False
            # 清空缓存
            torch.cuda.empty_cache()
    
    def safe_cuda_operation(self, func, *args, **kwargs):
        """安全的CUDA操作包装器"""
        try:
            if self.device.type == 'cuda':
                torch.cuda.synchronize()  # 同步确保之前操作完成
            
            result = func(*args, **kwargs)
            
            if self.device.type == 'cuda':
                torch.cuda.synchronize()  # 同步确保操作完成
            
            return result
            
        except RuntimeError as e:
            print(f"❌ CUDA 运行时错误: {e}")
            print("堆栈跟踪:")
            traceback.print_exc()
            
            # 尝试清理和恢复
            if self.device.type == 'cuda':
                torch.cuda.empty_cache()
            
            raise
    
    def get_memory_info(self):
        """获取内存信息"""
        if self.device.type == 'cuda':
            return {
                'allocated': torch.cuda.memory_allocated(0) / 1024**3,
                'cached': torch.cuda.memory_reserved(0) / 1024**3,
                'max_allocated': torch.cuda.max_memory_allocated(0) / 1024**3
            }
        return {}

    def to_device(self, data, device=None):
        """自动将数据移动到指定设备"""
        if device is None:
            device = self.device
        
        if isinstance(data, torch.Tensor):
            return data.to(device)
        elif isinstance(data, list):
            return [self.to_device(item, device) for item in data]
        elif isinstance(data, dict):
            return {k: self.to_device(v, device) for k, v in data.items()}
        else:
            return data

    def ensure_same_device(self, *tensors):
        """确保所有张量在同一设备上"""
        device_tensors = []
        for tensor in tensors:
            if isinstance(tensor, torch.Tensor):
                device_tensors.append(self.to_device(tensor))
            else:
                device_tensors.append(tensor)
        return device_tensors

# 初始化全局CUDA管理器
cuda_manager = CUDAManager()
device = cuda_manager.device

class PaperEmbedding:
    def __init__(self, use_gpu: bool = True, model_path: str = None):
        self.model = None
        self._is_loaded = False
        self._lock = threading.Lock()
        self._last_used_time = time.time()
        self._keep_alive_seconds = 30 * 60  # 30分钟
        self._shutdown_requested = False
        
        # 使用全局设备管理器
        self.device = device
        print(f"🎯 使用统一设备管理: {self.device}")
        
        # 强制使用gte-Qwen2-7B-instruct模型
        if model_path is None:
            self.model_path = r"C:\Users\xiongyuchen\.cache\huggingface\hub\models--Alibaba-NLP--gte-Qwen2-7B-instruct\snapshots\132a598ddb894f1fada52b5f124a429c48fc7aa1"
        else:
            self.model_path = model_path
        
        print(f"🎯 强制使用 gte-Qwen2-7B-instruct 模型")
        print(f"模型路径: {self.model_path}")
        
        # 针对大型模型的内存优化设置
        self._setup_large_model_environment()
        
        # 禁用轻量级模型回退，强制使用指定模型
        self._use_lightweight_model = False

        # 启动内存管理线程
        self._start_memory_manager()
        
        # 预加载模型
        self._init_model()
        
        # 注册退出清理
        atexit.register(self._cleanup_on_exit)

    def _start_memory_manager(self):
        """启动内存管理线程"""
        self._memory_manager_thread = threading.Thread(target=self._memory_manager_worker, daemon=True)
        self._memory_manager_thread.start()

    def _memory_manager_worker(self):
        """内存管理后台线程"""
        while not self._shutdown_requested:
            try:
                time.sleep(60)  # 每分钟检查一次
                
                if self._is_loaded and self.model is not None:
                    idle_time = time.time() - self._last_used_time
                    
                    # 如果超过保持时间，清理GPU内存
                    if idle_time > self._keep_alive_seconds:
                        print(f"🕐 模型已空闲 {idle_time/60:.1f}分钟，清理GPU内存...")
                        self._safe_clear_model()
                        
            except Exception as e:
                print(f"内存管理线程错误: {e}")

    def _safe_clear_model(self):
        """安全清理模型，保留结构但释放GPU内存"""
        with self._lock:
            if self.model is not None and self._is_loaded:
                try:
                    # 将模型移动到CPU以释放GPU内存
                    if hasattr(self.model, 'to'):
                        self.model.to('cpu')
                    
                    # 清理GPU缓存
                    cuda_manager.safe_cuda_operation(torch.cuda.empty_cache)
                    
                    self._is_loaded = False
                    print("✅ 已释放GPU内存，模型保持在CPU")
                    
                except Exception as e:
                    print(f"清理模型时出错: {e}")

    def _restore_model_to_gpu(self):
        """将模型恢复到GPU"""
        with self._lock:
            if self.model is not None and not self._is_loaded and self.device.type == 'cuda':
                try:
                    print("🔄 恢复模型到GPU...")
                    self.model.to(self.device)
                    self._is_loaded = True
                    print("✅ 模型已恢复到GPU")
                except Exception as e:
                    print(f"恢复模型到GPU失败: {e}")
                    # 如果恢复失败，保持在CPU模式
                    self.device = torch.device('cpu')

    def _setup_large_model_environment(self):
        """针对大型模型的内存优化环境设置"""
        # 内存分配策略优化
        os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True,max_split_size_mb:64'
        os.environ['CUDA_LAUNCH_BLOCKING'] = '0'
        
        # 针对大模型的优化设置
        os.environ['TRANSFORMERS_OFFLINE'] = '0'
        os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'
        os.environ['TOKENIZERS_PARALLELISM'] = 'false'
        
        # 禁用梯度计算以节省内存
        torch.set_grad_enabled(False)
        
        # 设置CUDA优化
        if torch.cuda.is_available():
            torch.backends.cudnn.benchmark = False
            torch.backends.cuda.matmul.allow_tf32 = True  # 允许TF32，平衡精度和性能
        
        # SSL设置
        os.environ['CURL_CA_BUNDLE'] = ''
        os.environ['REQUESTS_CA_BUNDLE'] = ''
        try:
            ssl._create_default_https_context = ssl._create_unverified_context
        except:
            pass

    def _ensure_model_loaded(self):
        """确保模型已加载并更新使用时间"""
        if not self._is_loaded:
            self._restore_model_to_gpu()
        
        self._last_used_time = time.time()

    def _init_model(self):
        """初始化模型 - 针对gte-Qwen2-7B-instruct优化"""
        with self._lock:
            if self._is_loaded:
                return
                
            print(f"🚀 正在预加载 gte-Qwen2-7B-instruct 模型到 {self.device}...")
            
            # 彻底清理内存
            self._force_memory_cleanup()
            
            try:
                start_time = time.time()
                
                if self.device.type == 'cuda':
                    # GPU加载：使用float16和内存优化
                    print("使用GPU优化加载策略...")
                    self.model = SentenceTransformer(
                        self.model_path,
                        device=self.device,
                        trust_remote_code=True,
                        model_kwargs={
                            'torch_dtype': torch.float16,  # 使用半精度节省内存
                            'low_cpu_mem_usage': True,
                            'attn_implementation': 'eager'  # 避免内存问题
                        }
                    )
                else:
                    # CPU加载
                    print("使用CPU加载策略...")
                    self.model = SentenceTransformer(
                        self.model_path,
                        device=self.device,
                        trust_remote_code=True,
                        model_kwargs={
                            'low_cpu_mem_usage': True
                        }
                    )
                
                # 模型优化设置
                self.model.max_seq_length = 256  # 限制序列长度以节省内存
                
                load_time = time.time() - start_time
                print(f"✅ gte-Qwen2-7B-instruct 模型预加载成功！")
                print(f"📊 嵌入维度: {self.model.get_sentence_embedding_dimension()}")
                print(f"⏱️ 加载耗时: {load_time:.2f}秒")
                print(f"💾 模型设备: {self.model.device}")
                
                self._is_loaded = True
                self._last_used_time = time.time()
                
            except Exception as e:
                print(f"❌ gte-Qwen2-7B-instruct 模型加载失败: {e}")
                print("💡 尝试使用CPU模式...")
                self._try_cpu_fallback()

    def _try_cpu_fallback(self):
        """CPU回退策略"""
        self.device = torch.device('cpu')
        self._force_memory_cleanup()
        
        try:
            print("🔄 在CPU上重新加载模型...")
            start_time = time.time()
            
            self.model = SentenceTransformer(
                self.model_path,
                device=self.device,
                trust_remote_code=True
            )
            
            self.model.max_seq_length = 128  # CPU上使用更短的序列
            
            load_time = time.time() - start_time
            print(f"✅ CPU模式加载成功，耗时: {load_time:.2f}秒")
            self._is_loaded = True
            
        except Exception as e:
            print(f"❌ CPU模式也失败: {e}")
            raise RuntimeError(f"无法加载 gte-Qwen2-7B-instruct 模型: {e}")

    def _force_memory_cleanup(self):
        """强制内存清理"""
        import gc
        
        # 清理Python垃圾
        gc.collect()
        
        # 使用CUDA管理器安全清理
        cuda_manager.safe_cuda_operation(torch.cuda.empty_cache)

    @lru_cache(maxsize=200)
    def _cached_embed_query(self, query: str) -> np.ndarray:
        """缓存查询嵌入 - 针对大模型优化"""
        self._ensure_model_loaded()
        retrieval_instruct = "Given a scientific domain as query, retrieve relevant papers that closely related to the domain. Note that the query should be a description and related keywords of the research field. The exact match of tokens does not matter, but the semantic meaning is crucial."
        prompt = f"Instruct: {retrieval_instruct}\nQuery: "
        
        with torch.no_grad():
            return cuda_manager.safe_cuda_operation(
                lambda: self.model.encode([query], prompt=prompt, show_progress_bar=False, batch_size=1)
            )

    def embed_query(self, queries: List[str]):
        '''
        嵌入查询 - 针对gte-Qwen2-7B-instruct优化
        '''
        try:
            self._ensure_model_loaded()
            
            if len(queries) == 0:
                return np.array([])
                
            retrieval_instruct = "Given a scientific domain as query, retrieve relevant papers that closely related to the domain. Note that the query should be a description and related keywords of the research field. The exact match of tokens does not matter, but the semantic meaning is crucial."
            prompt = f"Instruct: {retrieval_instruct}\nQuery: "
            
            # 单个查询使用缓存
            if len(queries) == 1:
                return self._cached_embed_query(queries[0])
            else:
                # 大模型使用更小的批处理
                batch_size = 1
                all_embeddings = []
                
                for i in range(0, len(queries), batch_size):
                    batch_queries = queries[i:i+batch_size]
                    
                    def process_batch():
                        with torch.no_grad():
                            return self.model.encode(
                                batch_queries, 
                                prompt=prompt, 
                                show_progress_bar=False,
                                batch_size=1,
                                convert_to_tensor=False,
                                normalize_embeddings=True
                            )
                    
                    batch_embeddings = cuda_manager.safe_cuda_operation(process_batch)
                    all_embeddings.append(batch_embeddings)
                    
                    # 每个批次后都清理内存
                    self._force_memory_cleanup()
                
                return np.vstack(all_embeddings)
                
        except Exception as e:
            print(f"embed_query 错误: {e}")
            self._force_memory_cleanup()
            raise
    
    def embed_query_papers(self, queries: List[Dict[str, str]]):
        '''嵌入论文查询 - 大模型优化'''
        try:
            if len(queries) == 0:
                return np.array([])
                
            self._ensure_model_loaded()
            paper_strings = [format_embedding_paper_string(query) for query in queries]
            
            prompt = "Instruct: 为检索与该论文内容相似的论文生成向量表示。\nQuery: "
            
            # 单文档处理避免内存溢出
            all_embeddings = []
            for paper_str in paper_strings:
                def process_single():
                    with torch.no_grad():
                        return self.model.encode(
                            [paper_str], 
                            prompt=prompt, 
                            show_progress_bar=False,
                            batch_size=1,
                            convert_to_tensor=False,
                            normalize_embeddings=True
                        )
                
                embedding = cuda_manager.safe_cuda_operation(process_single)
                all_embeddings.append(embedding[0])  # 取单个结果
                self._force_memory_cleanup()
            
            return np.array(all_embeddings)
            
        except Exception as e:
            print(f"embed_query_papers 错误: {e}")
            self._force_memory_cleanup()
            raise

    def embed_paper(self, documents: List[str]):
        '''
        嵌入论文 - 大模型内存安全版本
        '''
        try:
            if len(documents) == 0:
                return None
            if len(documents) > 5000:  # 大模型处理能力有限
                print(f"⚠️ 文档数量较多 ({len(documents)})，大模型处理可能需要较长时间")
                
            self._ensure_model_loaded()
            
            # 单文档处理确保内存安全
            batch_size = 1
            all_embeddings = []
            
            for i in range(0, len(documents), batch_size):
                batch_docs = documents[i:i+batch_size]
                
                def process_batch():
                    with torch.no_grad():
                        return self.model.encode(
                            batch_docs, 
                            show_progress_bar=False,
                            batch_size=1,
                            convert_to_tensor=False,
                            normalize_embeddings=True
                        )
                
                batch_embeddings = cuda_manager.safe_cuda_operation(process_batch)
                all_embeddings.append(batch_embeddings)
                
                # 每个文档后都清理内存
                self._force_memory_cleanup()
                
                # 进度显示
                if (i + 1) % 10 == 0:
                    print(f"📄 已处理 {i+1}/{len(documents)} 个文档")
            
            result = np.vstack(all_embeddings)
            print(f"✅ 文档嵌入完成，共处理 {len(documents)} 个文档")
            return result
            
        except Exception as e:
            print(f"embed_paper 错误: {e}")
            self._force_memory_cleanup()
            raise
    
    def clear_model(self):
        """清理模型"""
        if self.model is not None:
            try:
                # 安全移动到CPU
                if hasattr(self.model, 'to'):
                    self.model.to('cpu')
                self._force_memory_cleanup()
                self._is_loaded = False
                print("✅ 已清理模型内存")
            except Exception as e:
                print(f"清理模型时出错: {e}")

    def get_model_info(self) -> Dict:
        """获取模型信息"""
        if self.model is None:
            return {"status": "模型未初始化"}
        
        try:
            device = str(self.model.device) if hasattr(self.model, 'device') else "unknown"
            embedding_dim = self.model.get_sentence_embedding_dimension()
            max_seq_length = getattr(self.model, 'max_seq_length', 'unknown')
        except:
            device = "unknown"
            embedding_dim = "unknown"
            max_seq_length = "unknown"
        
        # 获取GPU内存信息
        gpu_info = cuda_manager.get_memory_info()
        gpu_info_str = {k: f"{v:.2f} GB" for k, v in gpu_info.items()} if gpu_info else {}
        
        return {
            "model_name": "gte-Qwen2-7B-instruct",
            "model_path": self.model_path,
            "device": device,
            "embedding_dimension": embedding_dim,
            "max_seq_length": max_seq_length,
            "preloaded": self._is_loaded,
            **gpu_info_str
        }

    def _cleanup_on_exit(self):
        """程序退出时的清理"""
        print("🧹 程序退出，清理模型...")
        self._shutdown_requested = True
        if self.model is not None:
            try:
                del self.model
                self._force_memory_cleanup()
                print("✅ 模型清理完成")
            except Exception as e:
                print(f"清理模型时出错: {e}")


class RetrievalEngine:
    def __init__(self, index_file: str = 'faiss_index.index', embedder_obj: PaperEmbedding = None, metadata: List[str] = None, if_clear: bool = True, lazy_init: bool = True):
        self.model = embedder_obj
        self.index_file = index_file
        self.if_clear = if_clear
        self.lazy_init = lazy_init
        
        # gte-Qwen2-7B-instruct的嵌入维度是3584
        self.embedding_dim = 3584
        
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
                    self.model._force_memory_cleanup()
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
        cuda_manager.safe_cuda_operation(torch.cuda.empty_cache)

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