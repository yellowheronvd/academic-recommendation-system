# 在这个文件中进行 author 的查询
import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

from collections import Counter
import pickle
import pandas as pd
import difflib
from typing import List, Dict, Any
from tqdm import tqdm
import json

from embed_paper import RetrievalEngine, PaperEmbedding
from preprocess.dataloader import load_paper_data
from query_expand import query_expand
from llm_explain import llm_explain

from logger_config import get_logger
logger = get_logger(__name__)

class AuthorQuery:
    def __init__(self, index_file: str = 'embedded_data/paper_embeddings.index', support_data_file: str = 'embedded_data/embedding_support_data.pkl', use_llm_expand: bool = True):
        self.use_llm_expand = use_llm_expand
        
        with open(support_data_file, 'rb') as f:
            support_data = pickle.load(f)
        self.retrieval_engine = RetrievalEngine(index_file, embedder_obj=PaperEmbedding(), metadata=support_data['embedding_metadata'], if_clear=True)
        self.author_paper_map = support_data['author_paper_map']
        self.paper_author_map = {}
        for author, papers in self.author_paper_map.items():
            if '未匹配' in author or 'nan' in str(author) or 'one' in str(author):
                continue
            for paper in papers:
                if paper not in self.paper_author_map:
                    self.paper_author_map[paper] = []
                self.paper_author_map[paper].append(author)   # 考虑一作和通讯作者

        self.paper_data_map = support_data['paper_data_map']
        self.author_data_map = support_data['author_data_map']
        # self.manager = manager  # 引用类型，我发现不需要这个
        # import pdb; pdb.set_trace()

        self.key_map = {
            "paper journal/conference name": "paper_journal_conference_name",
            "paper subject": "paper_subject",
            "paper project": "paper_project",
            "paper institution": "paper_institution"
        }

    def query_author(
        self,
        domain_name: str,
        top_k_paper: int = 900,   # 这里似乎最好还是根据领域的大小决定，或者我根据相关系数决定，lower bound
        use_llm_expand: bool = True
    ):
        # Step 1: 使用 LLM 扩充 query
        if use_llm_expand:
            llm_res = query_expand(domain_name)
            expanded_query = f'研究领域名称: {domain_name}, LLM 做出的诠释: {llm_res}'
            print(f'expanded_query: {expanded_query}')
        else:
            expanded_query = domain_name

        # TODO  hjf 负责，回头merge进来就好

        # Step 2: 生成 query
        retrieved_paper_list = self.retrieval_engine.search(expanded_query, top_k=top_k_paper)
        paper_list = [item[0] for item in retrieved_paper_list]
        score_list = [item[1] for item in retrieved_paper_list]
        # 对 score list 进行 min-max 归一化
        min_score = min(score_list)
        max_score = max(score_list)
        score_list = [(item - min_score) / (max_score - min_score) for item in score_list]

        # 
        # DEBUG retrieved_paper_list 中的每一个paper

        retrieved_author_scores = {}
        for paper, score in zip(paper_list, score_list):
            if paper not in self.paper_author_map:
                  # 咋会出现这种情况呢？？？  被我过滤掉了
                continue
            for author in set(self.paper_author_map[paper]):  # 取 set 避免一作和通讯作者重复，导致计算两次
                retrieved_author_scores[author] = retrieved_author_scores.get(author, 0) + score
        #   # DEBUG author list

        return expanded_query, retrieved_paper_list, retrieved_author_scores
    
    def query_author_by_author_papers(
        self,
        author_papers: List[str],
        top_k_paper: int = 1000,   # 这里似乎最好还是根据领域的大小决定，或者我根据相关系数决定，lower bound
    ):
        retrieved_paper_list = self.retrieval_engine.search_by_paper(author_papers, top_k=top_k_paper)
        author_paper_titles = [item['title'] for item in author_papers]
        # import pdb; pdb.set_trace()
        # NOTE 这样虽然也会误伤 coauthor 但我觉得是必要的，因为本身就是基于语义去检索的同类作者
        # paper_list_ = [item[0] for item in retrieved_paper_list]
        paper_list = [item[0] for item in retrieved_paper_list if item[0].split('@@@')[-1] not in author_paper_titles]
        score_list = [item[1] for item in retrieved_paper_list if item[0].split('@@@')[-1] not in author_paper_titles]
        # import pdb; pdb.set_trace()
        # 对 score list 进行 min-max 归一化
        min_score = min(score_list)
        max_score = max(score_list)
        score_list = [(item - min_score) / (max_score - min_score) for item in score_list]

        # 
        # DEBUG retrieved_paper_list 中的每一个paper

        retrieved_author_scores = {}
        for paper, score in zip(paper_list, score_list):
            if paper not in self.paper_author_map:
                  # 咋会出现这种情况呢？？？  被我过滤掉了
                continue
            for author in set(self.paper_author_map[paper]):  # 取 set 避免一作和通讯作者重复，导致计算两次
                retrieved_author_scores[author] = retrieved_author_scores.get(author, 0) + score
        #   # DEBUG author list

        return retrieved_paper_list, retrieved_author_scores
    
    
    def main_query_author(self, domain_names: List[str], store_excel: bool = True, top_k: int = 50) -> List[List[Dict[str, Any]]]:
        '''
        返回数据：List of top authors，这个 list 的 元素和输入的 domain name 一一对应
                top authors 是一个按照相关性得分降序排列的作者 list，list 的元素是 dict，包括了这个作者的所有信息和论文信息
                TODO 这里的作者的论文信息可以考虑异步加载，以减轻网络传输的负载
        '''
        # 
        
        if not os.path.exists('output'):
            os.makedirs('output')

        output_jsons = []

        

        for domain_name in tqdm(domain_names, desc='Processing domain names', total=len(domain_names)):
            llm_expanded_query, raw_paper_list, raw_author_scores = self.query_author(domain_name, use_llm_expand=self.use_llm_expand)
            print(f'len(raw_paper_list): {len(raw_paper_list)}')
            print(f'Length of raw_paper_list: {len(raw_paper_list)}')
            parsed_paper_res, parsed_author_paper_map = self.retrieval_engine.parse_results(raw_paper_list)
            print(f'len(parsed_author_paper_map): {len(parsed_author_paper_map)}')
            
            # augment parsed_author_paper_map
            for author, papers in parsed_author_paper_map.items():
                for paper in papers:
                    paper.update(self.paper_data_map.get(paper['doc_index'], {}))
                    # 使用字典映射批量修改键名
                    for old_key, new_key in self.key_map.items():
                        if old_key in paper:
                            paper[new_key] = paper.pop(old_key)
            print(list(parsed_author_paper_map.items())[-1])
            # 按照分数排序,取前10名
            sorted_authors = sorted(raw_author_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
            tmp_domain_result = {
                'LLM_explained_query': llm_expanded_query,
                'top_authors': []
            }
            
            default_d = {
                '作者单位': '未知',
                '发文总数': 0
            }
            # import pdb; pdb.set_trace()
            for author, score in sorted_authors:
                tmp_domain_result['top_authors'].append({
                    'name': author,
                    'author_info': self.author_data_map.get(author, default_d),
                    'score': score,
                    'papers': sorted(parsed_author_paper_map.get(author, dict()), key=lambda x: x['score'], reverse=True)
                })

            output_jsons.append(tmp_domain_result)
            # with open(f'output/{domain_name}_res.json', 'w', encoding='utf-8') as fp:
            #     json.dump(tmp_domain_result, fp, ensure_ascii=False, indent=4)
                
        # RETURN JSON
        # import pdb; pdb.set_trace()
        
        return output_jsons

    def _convert_key(self, author_map_data: dict):
        res = {
            'author_affi': author_map_data['作者单位'],
            'pub_count': author_map_data['发文总数'],
            'author_id': author_map_data['作者工号'],
        }
        return res
    def main_author_search_by_name(self, author_name: str):
        # authors = self.author_data_map.keys()
        matched_authors = []
        for author_id in self.author_data_map.keys():
            cur_author_name = author_id.split('-')[0].strip()
            score = difflib.SequenceMatcher(None, cur_author_name, author_name).ratio()
            # print('author_id: {}, cur_author_name: {}, author_name: {}, score: {}'.format(author_id, cur_author_name, author_name, score))
            if score > 0.9:
                matched_authors.append((author_id, score))
        matched_authors = sorted(matched_authors, key=lambda x: x[1], reverse=True)
        
        return [{'id': author_id, 'score': score, **self._convert_key(self.author_data_map[author_id])}for author_id, score in matched_authors]

    def main_search_similar_author(self, author_id: str, top_k: int = 50):
        '''
        '''
        author_papers = self.author_paper_map.get(author_id, [])
        author_papers = [self.paper_data_map[paper_id] for paper_id in author_papers if paper_id in self.paper_data_map]
        # import pdb; pdb.set_trace()
        if not author_papers:   
            return []
        # 这里的 author_id 是一个字符串，可能是一个作者的名字，也可能是一个作者的 id
        raw_paper_list, raw_author_scores = self.query_author_by_author_papers(author_papers)
        # import pdb; pdb.set_trace()
        print(f'len(raw_paper_list): {len(raw_paper_list)}')
        print(f'Length of raw_paper_list: {len(raw_paper_list)}')
        parsed_paper_res, parsed_author_paper_map = self.retrieval_engine.parse_results(raw_paper_list)
        print(f'len(parsed_author_paper_map): {len(parsed_author_paper_map)}')
        
        # augment parsed_author_paper_map
        for author, papers in parsed_author_paper_map.items():
            for paper in papers:
                paper.update(self.paper_data_map.get(paper['doc_index'], {}))
                # 使用字典映射批量修改键名
                for old_key, new_key in self.key_map.items():
                    if old_key in paper:
                        paper[new_key] = paper.pop(old_key)
        print(list(parsed_author_paper_map.items())[-1])
        # 按照分数排序,取前10名
        sorted_authors = sorted(raw_author_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        tmp_domain_result = {
            'LLM_explained_query': llm_explain(author_id,author_papers,0,user_call=True),
            'top_authors': []
        }
        
        default_d = {
            '作者单位': '未知',
            '发文总数': 0
        }
        # import pdb; pdb.set_trace()
        for author, score in sorted_authors:
            tmp_domain_result['top_authors'].append({
                'name': author,
                'author_info': self.author_data_map.get(author, default_d),
                'score': float(score),
                'papers': sorted(parsed_author_paper_map.get(author, dict()), key=lambda x: x['score'], reverse=True)
            })

        return [tmp_domain_result]
        

        
if __name__ == "__main__":
    kw_list = [
    '计算机视觉',
    #     '科学家流动', 
    #     '宋朝历史',
    #     '第二语言习得',
    #     '高能物理',
    #     '量子计算',
    #     '计算社会学',
    #     '刑法',
    #     '马克思主义哲学',
        

    #     # 再聚焦一点的研究领域
    #     '低光照图像增强',
    #     '宋朝士族政治对士人阶层的社会影响',
    #     '语音识别技术在第二语言习得中的应用',
    #     '超对称理论在粒子加速器实验中的验证',
    #     '社交网络分析中的信息传播模型',
    #     '刑法中网络犯罪的认定与惩罚机制',
    #     '马克思主义劳动理论与当代自动化生产模式'
    ]

    author_query = AuthorQuery(index_file='embedded_data/paper_embeddings.index', support_data_file='embedded_data/embedding_support_data.pkl')
    res = author_query.main_query_author(kw_list[:1])
    # import pdb; pdb.set_trace()

    # import pdb; pdb.set_trace()

    #author = '闵超-2212005'
    #author_query = AuthorQuery(index_file='embedded_data/paper_embeddings.index', support_data_file='embedded_data/embedding_support_data.pkl')
    #res = author_query.main_search_similar_author(author)
    #import pdb; pdb.set_trace()
    
    # Linux: conda activate CAR && cd backend && python query_author.py
    # Windows powershell: conda activate CAR; cd backend; python query_author.py
    # windows cmd: conda activate CAR && cd backend && python query_author.py