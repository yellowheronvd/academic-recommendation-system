#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
论文数据处理脚本
功能：
1. 逐行读取Excel文件
2. 批量进行embedding(batch size=10)
3. 将论文信息存入SQLite
4. 构建FAISS论文向量索引
5. 计算学者向量并构建索引
6. FAISS GPU加速
7. 进度条显示
8. 支持增量处理(路径改为新的xlsx文件即可)
"""

import os
import sys
import json
import sqlite3
import openpyxl
import numpy as np
from datetime import datetime
from typing import List, Dict, Tuple, Optional

# 导入进度条库
try:
    from tqdm import tqdm
except ImportError:
    print("Warning: tqdm not installed. Progress bar will not be displayed.")
    tqdm = lambda x, **kwargs: x

# 导入embedding功能
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from embedding import get_embedding, close_client

# 尝试导入FAISS并检测GPU
try:
    import faiss
    # 检测是否有GPU可用
    has_gpu = faiss.get_num_gpus() > 0
    print(f"FAISS initialized. GPU available: {has_gpu}")
except ImportError:
    print("Error: FAISS not installed. Please install with 'pip install faiss-cpu' or 'pip install faiss-gpu'", file=sys.stderr)
    sys.exit(1)


class PaperProcessor:
    def __init__(self, excel_path: str, db_path: str = r'D:\hjf\academic-recommendation-system\backend\data\papers.db', batch_size: int = 10, checkpoint_interval: int = 10000):
        """初始化处理器"""
        self.excel_path = excel_path
        self.db_path = db_path
        self.batch_size = batch_size
        self.checkpoint_interval = checkpoint_interval  # 检查点间隔
        self.paper_index = None  # FAISS论文索引
        self.scholar_index = None  # FAISS学者索引
        self.paper_vectors = []  # 论文向量列表
        self.scholar_vectors = []  # 学者向量列表
        self.scholar_papers = {}  # 学者论文映射 {scholar_id: [paper_vectors]}
        self.conn = None
        self.cursor = None
        self.processed_count = 0  # 已处理的论文数
        self.vector_dimension = None  # 向量维度
        self.api_calls = []  # API调用时间记录
        self.max_api_calls_per_minute = 50  # 每分钟最大API调用次数
        self.base_vector_id = 0  # 基础向量ID，用于增量计算
        self.vectors_file = r'D:\hjf\academic-recommendation-system\embedded_data\all_vectors.npy'  # 向量文件路径
        self.load_existing_indexes()  # 尝试加载已有的索引
        
    def load_existing_indexes(self):
        """加载已有的FAISS索引"""
        import os
        
        # 加载论文索引
        paper_index_path = r'D:\hjf\academic-recommendation-system\embedded_data\paper_index.faiss'
        if os.path.exists(paper_index_path):
            try:
                self.paper_index = faiss.read_index(paper_index_path)
                # 设置基础向量ID为当前索引中的向量数量
                self.base_vector_id = self.paper_index.ntotal
                print(f"Loaded existing paper index with {self.paper_index.ntotal} vectors")
                print(f"Base vector ID set to: {self.base_vector_id}")
            except Exception as e:
                print(f"Error loading existing paper index: {e}")
                self.paper_index = None
                self.base_vector_id = 0
        
        # 加载学者索引
        scholar_index_path = r'D:\hjf\academic-recommendation-system\embedded_data\scholar_index.faiss'
        if os.path.exists(scholar_index_path):
            try:
                self.scholar_index = faiss.read_index(scholar_index_path)
                print(f"Loaded existing scholar index with {self.scholar_index.ntotal} vectors")
            except Exception as e:
                print(f"Error loading existing scholar index: {e}")
                self.scholar_index = None
    
    def connect_db(self):
        """连接数据库"""
        import os
        # 打印数据库文件路径
        db_full_path = os.path.abspath(self.db_path)
        print(f"Database file path: {db_full_path}")
        
        # 确保目录存在
        db_dir = os.path.dirname(db_full_path)
        if db_dir and not os.path.exists(db_dir):
            os.makedirs(db_dir, exist_ok=True)
            print(f"Created directory: {db_dir}")
        
        try:
            self.conn = sqlite3.connect(self.db_path)
            self.cursor = self.conn.cursor()
            print(f"Successfully connected to database: {db_full_path}")
            self.create_tables()
        except Exception as e:
            print(f"Error connecting to database: {e}")
            raise

    def create_tables(self):
        """创建数据库表"""
        # 论文表
        self.cursor.execute('''
        CREATE TABLE IF NOT EXISTS papers (
            paper_id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            keywords TEXT,
            publish_time TEXT,
            venue TEXT,
            vector_id INTEGER,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        ''')
        
        # 学者表
        self.cursor.execute('''
        CREATE TABLE IF NOT EXISTS scholars (
            scholar_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            department TEXT,
            paper_count INTEGER DEFAULT 0,
            llm_explain TEXT,
            vector_id INTEGER,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        ''')
        
        # 论文-作者关联表
        self.cursor.execute('''
        CREATE TABLE IF NOT EXISTS paper_authors (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            paper_id TEXT NOT NULL,
            scholar_id TEXT NOT NULL,
            UNIQUE(paper_id, scholar_id),
            FOREIGN KEY (paper_id) REFERENCES papers(paper_id) ON DELETE CASCADE,
            FOREIGN KEY (scholar_id) REFERENCES scholars(scholar_id) ON DELETE CASCADE
        )
        ''')
        
        # 创建索引
        self.cursor.execute('CREATE INDEX IF NOT EXISTS idx_paper_authors_paper ON paper_authors(paper_id)')
        self.cursor.execute('CREATE INDEX IF NOT EXISTS idx_paper_authors_scholar ON paper_authors(scholar_id)')
        
        self.conn.commit()
    
    def read_excel(self):
        """读取Excel文件"""
        wb = openpyxl.load_workbook(self.excel_path)
        sheet = wb.active
        
        # 跳过表头，从第二行开始读取
        for row in range(2, sheet.max_row + 1):
            try:
                title = sheet.cell(row=row, column=1).value
                venue = sheet.cell(row=row, column=2).value
                level1_discipline = sheet.cell(row=row, column=3).value
                degree_discipline = sheet.cell(row=row, column=4).value
                publish_time = sheet.cell(row=row, column=5).value
                research_direction = sheet.cell(row=row, column=6).value
                author_keywords = sheet.cell(row=row, column=7).value
                keywords = sheet.cell(row=row, column=8).value
                member_info = sheet.cell(row=row, column=9).value
                organization = sheet.cell(row=row, column=10).value
                
                # 构建论文ID（使用标题的哈希值）
                paper_id = f"paper_{hash(title)}_{row}" if title else f"paper_{row}"
                
                # 提取作者信息
                authors = self._parse_authors(member_info)
                
                # 构建用于embedding的文本
                embed_text = self._build_embed_text(
                    title, level1_discipline, degree_discipline, 
                    research_direction, author_keywords, keywords
                )
                
                # 构建真正的关键词字段
                real_keywords = []
                if author_keywords:
                    real_keywords.append(author_keywords)
                if keywords:
                    real_keywords.append(keywords)
                real_keywords_str = " ".join(real_keywords)
                
                yield paper_id, title, venue, publish_time, embed_text, authors, organization, real_keywords_str
                
            except Exception as e:
                print(f"Error reading row {row}: {e}")
                continue
    
    def _parse_authors(self, member_info: str) -> List[Dict[str, str]]:
        """解析作者信息"""
        authors = []
        if not member_info:
            return authors
        
        try:
            # 尝试解析JSON格式
            import json
            import ast
            # 清理member_info，移除可能的多余字符
            member_info_clean = member_info.strip()
            # 检查是否是有效的JSON格式
            if member_info_clean.startswith('[') and member_info_clean.endswith(']'):
                try:
                    # 首先尝试直接解析
                    member_list = json.loads(member_info_clean)
                except json.JSONDecodeError:
                    # 如果失败，尝试使用ast.literal_eval（更宽容的解析）
                    member_list = ast.literal_eval(member_info_clean)
                
                if isinstance(member_list, list):
                    for i, member in enumerate(member_list):
                        if isinstance(member, dict):
                            # 提取字段，支持不同的键名格式
                            name = member.get('姓名', member.get('name', member.get('Name', '')))
                            employee_id = member.get('工号/学号', member.get('工号', member.get('学号', member.get('employee_id', ''))))
                            dept = member.get('单位', member.get('department', member.get('dept', '')))
                            
                            if not name:
                                continue
                            
                            # 构建学者ID
                            if employee_id:
                                scholar_id = f"scholar_{employee_id}"
                            else:
                                scholar_id = f"scholar_{hash(name)}_{i}"

                            authors.append({
                                'id': scholar_id,
                                'name': name,
                                'department': dept
                            })
                
        except (json.JSONDecodeError, SyntaxError) as e:
            print(f"JSON decode error: {e}")
            print(f"Original member info: {member_info[:100]}...")  # 打印部分原始信息用于调试
            # 如果不是JSON格式，尝试简单解析
            author_list = member_info.split(';') if ';' in member_info else member_info.split(',')
            for i, author_str in enumerate(author_list):
                author_str = author_str.strip()
                if not author_str:
                    continue
                
                # 提取姓名和单位
                if '(' in author_str and ')' in author_str:
                    name = author_str.split('(')[0].strip()
                    dept = author_str.split('(')[1].rstrip(')').strip()
                else:
                    name = author_str.strip()
                    dept = ""
                
                # 构建学者ID
                scholar_id = f"scholar_{hash(name)}_{i}"
                authors.append({
                    'id': scholar_id,
                    'name': name,
                    'department': dept
                })
        except Exception as e:
            print(f"Error parsing authors: {e}")
        
        return authors
    
    def _build_embed_text(self, title, level1_discipline, degree_discipline, 
                          research_direction, author_keywords, keywords) -> str:
        """构建用于embedding的文本"""
        parts = [title or ""]
        if level1_discipline:
            parts.append(level1_discipline)
        if degree_discipline:
            parts.append(degree_discipline)
        if research_direction:
            parts.append(research_direction)
        if author_keywords:
            parts.append(author_keywords)
        if keywords:
            parts.append(keywords)
        return " ".join(parts)
        
    def _check_api_rate_limit(self):
        """检查API调用速率限制"""
        import time
        
        # 清理1分钟前的调用记录
        current_time = time.time()
        self.api_calls = [t for t in self.api_calls if current_time - t < 60]
        
        # 检查是否达到限制
        if len(self.api_calls) >= self.max_api_calls_per_minute:
            # 计算需要等待的时间
            oldest_call = min(self.api_calls)
            wait_time = 60 - (current_time - oldest_call)
            if wait_time > 0:
                print(f"API rate limit reached. Waiting for {wait_time:.2f} seconds...")
                time.sleep(wait_time)
        
        # 记录本次调用
        self.api_calls.append(time.time())
    
    def process_batch(self, batch):
        """处理一批论文"""
        if not batch:
            return
        
        # 提取需要embedding的文本
        texts = [item[4] for item in batch]
        paper_ids = [item[0] for item in batch]
        
        # 检查API速率限制
        self._check_api_rate_limit()
        
        # 获取embedding
        embed_dict = get_embedding(texts)
        
        # 临时存储本次batch的向量
        batch_vectors = []
        
        # 处理每篇论文
        for i, item in enumerate(batch):
            paper_id, title, venue, publish_time, embed_text, authors, organization, real_keywords_str = item
            
            # 获取向量
            vector = embed_dict.get(embed_text)
            if not vector:
                print(f"Warning: No embedding for paper {paper_id}")
                continue
            
            # 存储向量
            vector_id = self.base_vector_id + len(self.paper_vectors)
            self.paper_vectors.append(vector)
            batch_vectors.append(vector)
            
            # 转换发布时间
            publish_time_int = self._parse_publish_time(publish_time)
            
            # 存储论文信息
            self.cursor.execute(
                "INSERT OR REPLACE INTO papers (paper_id, title, keywords, publish_time, venue, vector_id) VALUES (?, ?, ?, ?, ?, ?)",
                (paper_id, title, real_keywords_str, publish_time_int, venue, vector_id)
            )
            
            # 处理作者
            for author in authors:
                scholar_id = author['id']
                scholar_name = author['name']
                scholar_dept = author['department']
                
                # 存储学者信息
                self.cursor.execute(
                    "INSERT OR IGNORE INTO scholars (scholar_id, name, department) VALUES (?, ?, ?)",
                    (scholar_id, scholar_name, scholar_dept)
                )
                
                # 更新论文计数
                self.cursor.execute(
                    "UPDATE scholars SET paper_count = paper_count + 1 WHERE scholar_id = ?",
                    (scholar_id,)
                )
                
                # 存储论文-作者关联
                try:
                    self.cursor.execute(
                        "INSERT OR IGNORE INTO paper_authors (paper_id, scholar_id) VALUES (?, ?)",
                        (paper_id, scholar_id)
                    )
                except Exception as e:
                    print(f"Error inserting paper-author relation: {e}")
                
                # 记录学者的论文向量
                if scholar_id not in self.scholar_papers:
                    self.scholar_papers[scholar_id] = []
                self.scholar_papers[scholar_id].append(vector)
        
        # 保存本次batch的向量到npy文件
        if batch_vectors:
            self.save_vectors_to_npy(batch_vectors)
        
        self.conn.commit()
    
    def _parse_publish_time(self, publish_time):
        """解析发布时间"""
        if not publish_time:
            return None
        
        try:
            # 尝试不同格式
            if isinstance(publish_time, int):
                # 如果是整数，假设是年份
                return str(publish_time)
            elif isinstance(publish_time, str):
                # 尝试YYYY格式
                stripped_time = publish_time.strip()
                if len(stripped_time) == 4:
                    return stripped_time
                # 尝试YYYY-MM-DD格式
                try:
                    dt = datetime.strptime(stripped_time, '%Y-%m-%d')
                    return stripped_time
                except ValueError:
                    # 尝试其他常见日期格式
                    try:
                        dt = datetime.strptime(stripped_time, '%Y/%m/%d')
                        return dt.strftime('%Y-%m-%d')
                    except ValueError:
                        # 尝试MM/DD/YYYY格式
                        try:
                            dt = datetime.strptime(stripped_time, '%m/%d/%Y')
                            return dt.strftime('%Y-%m-%d')
                        except ValueError:
                            # 尝试其他格式，只提取年份
                            import re
                            year_match = re.search(r'\d{4}', stripped_time)
                            if year_match:
                                return year_match.group()
        except Exception as e:
            print(f"Error parsing publish time: {e}")
            return None
        
        return None
    
    def build_faiss_indexes(self, from_npy=False):
        """构建FAISS索引"""
        if from_npy:
            # 从npy文件加载向量
            paper_vectors = self.load_vectors_from_npy()
            if not paper_vectors:
                print("No vectors found in npy file")
                return
        else:
            # 使用内存中的向量
            paper_vectors = self.paper_vectors
        
        # 构建论文索引
        if paper_vectors:
            dimension = len(paper_vectors[0])
            self.vector_dimension = dimension
            paper_vectors_np = np.array(paper_vectors, dtype=np.float32)
            
            # 创建新索引（从npy文件构建时总是重新创建）
            if has_gpu:
                # 使用GPU索引
                res = faiss.StandardGpuResources()
                self.paper_index = faiss.GpuIndexFlatL2(res, dimension)
                self.paper_index.add(paper_vectors_np)
                # 转换回CPU索引以保存
                self.paper_index = faiss.index_gpu_to_cpu(self.paper_index)
            else:
                # 使用CPU索引
                self.paper_index = faiss.IndexFlatL2(dimension)
                self.paper_index.add(paper_vectors_np)
            
            # 保存索引
            faiss.write_index(self.paper_index, r'D:\hjf\academic-recommendation-system\embedded_data\paper_index.faiss')
            print(f"Updated paper index with {self.paper_index.ntotal} vectors")
        
        # 计算学者向量并构建索引
        if not from_npy:
            # 只有在非npy模式下才计算学者向量
            self._compute_scholar_vectors()
        
        if self.scholar_vectors:
            dimension = len(self.scholar_vectors[0])
            scholar_vectors_np = np.array(self.scholar_vectors, dtype=np.float32)
            
            # 创建新索引
            if has_gpu:
                # 使用GPU索引
                res = faiss.StandardGpuResources()
                self.scholar_index = faiss.GpuIndexFlatL2(res, dimension)
                self.scholar_index.add(scholar_vectors_np)
                # 转换回CPU索引以保存
                self.scholar_index = faiss.index_gpu_to_cpu(self.scholar_index)
            else:
                # 使用CPU索引
                self.scholar_index = faiss.IndexFlatL2(dimension)
                self.scholar_index.add(scholar_vectors_np)
            
            # 保存索引
            faiss.write_index(self.scholar_index, r'D:\hjf\academic-recommendation-system\embedded_data\scholar_index.faiss')
            print(f"Updated scholar index with {self.scholar_index.ntotal} vectors")
    
    def build_indexes_from_npy(self):
        """从npy文件构建索引（独立功能）"""
        print("Building indexes from npy file...")
        self.build_faiss_indexes(from_npy=True)
        print("Index building completed")
    
    def _compute_scholar_vectors(self):
        """计算学者向量（加权平均）"""
        scholar_id_map = []  # 学者ID映射 [scholar_id]
        
        for scholar_id, vectors in self.scholar_papers.items():
            if vectors:
                # 简单平均
                avg_vector = np.mean(vectors, axis=0).tolist()
                self.scholar_vectors.append(avg_vector)
                scholar_id_map.append(scholar_id)
                
                # 更新学者向量ID
                vector_id = len(self.scholar_vectors) - 1
                self.cursor.execute(
                    "UPDATE scholars SET vector_id = ? WHERE scholar_id = ?",
                    (vector_id, scholar_id)
                )
        
        self.conn.commit()
    
    def compute_scholar_vectors_from_db(self):
        """从数据库计算学者向量（独立功能）"""
        print("Computing scholar vectors from database...")
        
        try:
            # 连接数据库
            self.connect_db()
            
            # 清空现有学者向量
            self.scholar_vectors = []
            self.scholar_papers = {}
            
            # 从npy文件加载所有向量（只加载一次）
            all_vectors = self.load_vectors_from_npy()
            if not all_vectors:
                print("No vectors available in npy file")
                return
            
            # 查询所有学者
            self.cursor.execute("SELECT scholar_id FROM scholars")
            scholars = self.cursor.fetchall()
            
            print(f"Found {len(scholars)} scholars to process")
            
            # 为每个学者查询其论文向量
            for idx, (scholar_id,) in enumerate(scholars, 1):
                # 查询学者的所有论文
                self.cursor.execute(
                    "SELECT p.vector_id FROM papers p JOIN paper_authors pa ON p.paper_id = pa.paper_id WHERE pa.scholar_id = ?",
                    (scholar_id,)
                )
                paper_vector_ids = [row[0] for row in self.cursor.fetchall()]
                
                # 如果学者有论文
                if paper_vector_ids:
                    # 提取学者的论文向量
                    scholar_vectors = []
                    for vector_id in paper_vector_ids:
                        if 0 <= vector_id < len(all_vectors):
                            scholar_vectors.append(all_vectors[vector_id])
                    
                    # 计算平均向量
                    if scholar_vectors:
                        self.scholar_papers[scholar_id] = scholar_vectors
                
                # 显示进度
                if idx % 100 == 0:
                    print(f"Processed {idx}/{len(scholars)} scholars...")
            
            # 计算学者向量
            self._compute_scholar_vectors()
            
            # 构建学者索引
            if self.scholar_vectors:
                dimension = len(self.scholar_vectors[0])
                scholar_vectors_np = np.array(self.scholar_vectors, dtype=np.float32)
                
                # 创建新索引
                if has_gpu:
                    # 使用GPU索引
                    res = faiss.StandardGpuResources()
                    self.scholar_index = faiss.GpuIndexFlatL2(res, dimension)
                    self.scholar_index.add(scholar_vectors_np)
                    # 转换回CPU索引以保存
                    self.scholar_index = faiss.index_gpu_to_cpu(self.scholar_index)
                else:
                    # 使用CPU索引
                    self.scholar_index = faiss.IndexFlatL2(dimension)
                    self.scholar_index.add(scholar_vectors_np)
                
                # 保存索引
                faiss.write_index(self.scholar_index, r'D:\hjf\academic-recommendation-system\embedded_data\scholar_index.faiss')
                print(f"Updated scholar index with {self.scholar_index.ntotal} vectors")
        finally:
            # 关闭连接
            if self.conn:
                try:
                    self.conn.close()
                    print("Database connection closed")
                except Exception as e:
                    print(f"Error closing database connection: {e}")
            print("Scholar vector computation completed")
    def update_scholar_llm_explain(self, scholar_id, llm_explain):
        """更新学者的LLM解释"""
        try:
            self.cursor.execute(
                "UPDATE scholars SET llm_explain = ? WHERE scholar_id = ?",
                (llm_explain, scholar_id)
            )
            self.conn.commit()
            return True
        except Exception as e:
            print(f"Error updating scholar LLM explain: {e}")
            return False
    
    def process(self, build_index=False):
        """主处理流程"""
        print("Starting paper processing...")
        
        try:
            # 连接数据库
            self.connect_db()
            
            # 读取Excel并批量处理
            batch = []
            total = 0
            
            # 获取总行数用于进度条
            wb = openpyxl.load_workbook(self.excel_path)
            sheet = wb.active
            total_rows = sheet.max_row - 1  # 减去表头
            
            print(f"Total papers to process: {total_rows}")
            
            # 使用进度条
            with tqdm(total=total_rows, desc="Processing papers") as pbar:
                for item in self.read_excel():
                    batch.append(item)
                    total += 1
                    self.processed_count += 1
                    
                    # 更新进度条
                    pbar.update(1)
                    
                    # 达到batch size时处理
                    if len(batch) >= self.batch_size:
                        self.process_batch(batch)
                        batch = []
                    
                    # 检查点
                    if self.processed_count % self.checkpoint_interval == 0:
                        print(f"Checkpoint reached: {self.processed_count} papers processed")
                        # 保存中间状态
                        self._save_checkpoint()
            
            # 处理剩余批次
            if batch:
                print(f"Processing final batch...")
                self.process_batch(batch)
            
            # 构建FAISS索引（可选）
            if build_index:
                print("Building FAISS indexes...")
                self.build_faiss_indexes()
            else:
                print("Skipping index building (can be done later with build_indexes_from_npy())")
        finally:
            # 关闭连接
            if self.conn:
                try:
                    self.conn.close()
                    print("Database connection closed")
                except Exception as e:
                    print(f"Error closing database connection: {e}")
            
            # 关闭OpenAI客户端
            try:
                close_client()
            except Exception as e:
                print(f"Error closing OpenAI client: {e}")
            
            print(f"Processing completed. Total papers: {total}")
    
    def _save_checkpoint(self):
        """保存检查点"""
        # 提交当前事务
        if self.conn:
            self.conn.commit()
            print(f"Checkpoint saved: {self.processed_count} papers processed")
        
        # 可以在这里添加更多检查点信息，比如保存已处理的行号等
    
    def save_vectors_to_npy(self, vectors):
        """将向量保存到npy文件（追加模式）"""
        import os
        
        # 确保目录存在
        vectors_dir = os.path.dirname(self.vectors_file)
        if vectors_dir and not os.path.exists(vectors_dir):
            os.makedirs(vectors_dir, exist_ok=True)
            print(f"Created directory: {vectors_dir}")
        
        try:
            # 转换为numpy数组
            vectors_np = np.array(vectors, dtype=np.float32)
            
            # 检查文件是否存在
            if os.path.exists(self.vectors_file):
                # 加载现有向量
                existing_vectors = np.load(self.vectors_file)
                # 追加新向量
                combined_vectors = np.vstack([existing_vectors, vectors_np])
                # 保存
                np.save(self.vectors_file, combined_vectors)
                print(f"Appended {len(vectors_np)} vectors to {self.vectors_file}")
            else:
                # 新文件
                np.save(self.vectors_file, vectors_np)
                print(f"Saved {len(vectors_np)} vectors to {self.vectors_file}")
        except Exception as e:
            print(f"Error saving vectors to npy file: {e}")
    
    def load_vectors_from_npy(self):
        """从npy文件加载向量"""
        try:
            if os.path.exists(self.vectors_file):
                vectors = np.load(self.vectors_file)
                print(f"Loaded {len(vectors)} vectors from {self.vectors_file}")
                return vectors.tolist()
            else:
                print(f"Vectors file not found: {self.vectors_file}")
                return []
        except Exception as e:
            print(f"Error loading vectors from npy file: {e}")
            return []


if __name__ == "__main__":
    # 检查依赖
    required_packages = ['openpyxl', 'faiss', 'numpy']
    optional_packages = ['tqdm']  # 可选依赖
    missing = []
    
    for pkg in required_packages:
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)
    
    if missing:
        print(f"Missing packages: {', '.join(missing)}")
        print("Please install with: pip install " + ' '.join(missing))
        sys.exit(1)
    
    # 解析命令行参数
    import argparse
    parser = argparse.ArgumentParser(description='论文数据处理工具')
    parser.add_argument('--excel', type=str, default=r"D:\hjf\academic-recommendation-system\backend\data\2000-2024论文数据.xlsx", help='Excel文件路径')
    parser.add_argument('--mode', type=str, choices=['process', 'build_index', 'compute_scholar_vectors'], default='process', help='操作模式：process（处理数据）、build_index（构建索引）或compute_scholar_vectors（计算学者向量）')
    parser.add_argument('--build-index', action='store_true', help='处理数据时是否同时构建索引')
    parser.add_argument('--batch-size', type=int, default=10, help='批处理大小')
    parser.add_argument('--checkpoint-interval', type=int, default=10000, help='检查点间隔')
    
    args = parser.parse_args()
    
    if args.mode == 'process':
        # 运行处理
        processor = PaperProcessor(args.excel, batch_size=args.batch_size, checkpoint_interval=args.checkpoint_interval)
        processor.process(build_index=args.build_index)
    elif args.mode == 'build_index':
        # 只构建索引
        processor = PaperProcessor(args.excel)  # excel_path 在这里不重要
        processor.build_indexes_from_npy()
    elif args.mode == 'compute_scholar_vectors':
        # 只计算学者向量
        processor = PaperProcessor(args.excel)  # excel_path 在这里不重要
        processor.compute_scholar_vectors_from_db()
