#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
论文数据处理脚本
功能：
1. 逐行读取Excel文件
2. 批量进行embedding（batch size=10）
3. 将论文信息存入SQLite
4. 构建FAISS论文向量索引
5. 计算学者向量并构建索引
6. 检查点机制（每1万条）
7. FAISS GPU加速
8. 进度条显示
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
from embedding import get_embedding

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
    def __init__(self, excel_path: str, db_path: str = 'D:\hjf\academic-recommendation-system\backend\data\papers.db', batch_size: int = 10, checkpoint_interval: int = 10000):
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
            publish_time INTEGER,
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
                
                yield paper_id, title, venue, publish_time, embed_text, authors, organization
                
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
            member_list = json.loads(member_info)
            
            for i, member in enumerate(member_list):
                name = member.get('姓名', '')
                employee_id = member.get('工号/学号', '')
                dept = member.get('单位', '')
                
                if not name:
                    continue
                

                scholar_id = f"scholar_{employee_id}"

                authors.append({
                    'id': scholar_id,
                    'name': name,
                    'department': dept
                })
                
        except json.JSONDecodeError:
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
        
        return authors
    
    def _build_embed_text(self, title, level1_discipline, degree_discipline, 
                          research_direction, author_keywords, keywords) -> str:
        """构建用于embedding的文本"""
        parts = [title or ""]
        if level1_discipline:
            parts.append(f"一级学科: {level1_discipline}")
        if degree_discipline:
            parts.append(f"学位学科: {degree_discipline}")
        if research_direction:
            parts.append(f"研究方向: {research_direction}")
        if author_keywords:
            parts.append(f"作者关键词: {author_keywords}")
        if keywords:
            parts.append(f"关键字: {keywords}")
        return " ".join(parts)
    
    def __init__(self, excel_path: str, db_path: str = 'papers.db', batch_size: int = 10, checkpoint_interval: int = 10000):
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
        self.api_calls = []  # API调用时间记录
        self.max_api_calls_per_minute = 50  # 每分钟最大API调用次数
    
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
        
        # 处理每篇论文
        for i, item in enumerate(batch):
            paper_id, title, venue, publish_time, embed_text, authors, organization = item
            
            # 获取向量
            vector = embed_dict.get(embed_text)
            if not vector:
                print(f"Warning: No embedding for paper {paper_id}")
                continue
            
            # 存储向量
            vector_id = len(self.paper_vectors)
            self.paper_vectors.append(vector)
            
            # 转换发布时间
            publish_time_int = self._parse_publish_time(publish_time)
            
            # 存储论文信息
            self.cursor.execute(
                "INSERT OR REPLACE INTO papers (paper_id, title, keywords, publish_time, venue, vector_id) VALUES (?, ?, ?, ?, ?, ?)",
                (paper_id, title, embed_text, publish_time_int, venue, vector_id)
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
        
        self.conn.commit()
    
    def _parse_publish_time(self, publish_time):
        """解析发布时间"""
        if not publish_time:
            return None
        
        try:
            # 尝试不同格式
            if isinstance(publish_time, int):
                return publish_time
            elif isinstance(publish_time, str):
                # 尝试YYYY格式
                if len(publish_time.strip()) == 4:
                    return int(publish_time.strip())
                # 尝试其他格式
                dt = datetime.strptime(publish_time.strip(), '%Y-%m-%d')
                return dt.year
        except Exception:
            return None
        
        return None
    
    def build_faiss_indexes(self):
        """构建FAISS索引"""
        # 构建论文索引
        if self.paper_vectors:
            dimension = len(self.paper_vectors[0])
            paper_vectors_np = np.array(self.paper_vectors, dtype=np.float32)
            
            # 根据是否有GPU选择索引类型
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
            
            faiss.write_index(self.paper_index, 'paper_index.faiss')
            print(f"Built paper index with {self.paper_index.ntotal} vectors")
        
        # 计算学者向量并构建索引
        self._compute_scholar_vectors()
        if self.scholar_vectors:
            dimension = len(self.scholar_vectors[0])
            scholar_vectors_np = np.array(self.scholar_vectors, dtype=np.float32)
            
            # 根据是否有GPU选择索引类型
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
            
            faiss.write_index(self.scholar_index, 'scholar_index.faiss')
            print(f"Built scholar index with {self.scholar_index.ntotal} vectors")
    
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
    
    def process(self):
        """主处理流程"""
        print("Starting paper processing...")
        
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
        
        # 构建FAISS索引
        print("Building FAISS indexes...")
        self.build_faiss_indexes()
        
        # 关闭连接
        self.conn.close()
        print(f"Processing completed. Total papers: {total}")
    
    def _save_checkpoint(self):
        """保存检查点"""
        # 提交当前事务
        if self.conn:
            self.conn.commit()
            print(f"Checkpoint saved: {self.processed_count} papers processed")
        
        # 可以在这里添加更多检查点信息，比如保存已处理的行号等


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
    
    # 运行处理
    excel_path = r"D:\hjf\academic-recommendation-system\backend\data\2000-2024论文数据.xlsx"
    processor = PaperProcessor(excel_path, batch_size=10, checkpoint_interval=10000)
    processor.process()
