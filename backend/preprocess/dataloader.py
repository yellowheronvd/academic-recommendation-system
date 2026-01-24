# load 论文数据
# 论文的key就用 {first_author}-{title} 来表示

import pandas as pd
import os
from tqdm import tqdm
import sys
from typing import List, Dict, Any, Tuple, Union, Set
from functools import lru_cache

root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

sys.path.append(root_dir)

# @lru_cache(maxsize=None)
def load_paper_data(path: str) -> Tuple[
    Dict[str, Dict[str, str]], 
    Dict[str, Set[str]], 
    Dict[str, Dict[str, Union[str, int]]]]:
    '''
    返回三个字典: 
        paper_data_map: key 为 {first_author}-{last_author}-{title}，value 为 字典，是论文的各种详细信息
        author_paper_map: key 为 作者名，value 为 集合，是该作者所有的论文 key
        author_data_map: key 为 作者名，value 为 字典，是该作者的详细信息
    ''' 
    paper_data = pd.read_excel(path)
    paper_data_map = dict()
    author_paper_map = dict()
    author_data_map = dict()
    kw_isna, kw_notna = 0, 0
    for idx, row in tqdm(paper_data.iterrows(), total=len(paper_data)):
        if pd.isna(row['第一作者']) or not wash_author(row['第一作者']):
            first_author = 'none'
        else:
            first_author = str(row['第一作者']) + '-' + str(row['第一作者工号'])
            cur_value = {
                    '作者单位': row['第一作者单位'],
                    '作者工号': row['第一作者工号'],
                }
            if first_author not in author_data_map:
                author_data_map[first_author] = cur_value
            else:
                author_data_map[first_author] = update_dict(author_data_map[first_author], cur_value)
                
            
            
        
        title = row['标题']
        last_author = row['校内通讯作者名']
        if pd.isna(last_author) or not wash_author(last_author):
            last_author = 'none'

        else:
            last_author = str(last_author) + '-' + str(row['校内通讯作者工号'])
            cur_value = {
                    '作者单位': row['校内通讯作者单位'],
                    '作者工号': row['校内通讯作者工号'],
                }
            if last_author not in author_data_map:
                author_data_map[last_author] = cur_value
            else:
                author_data_map[last_author] = update_dict(author_data_map[last_author], cur_value)
                
  

            
        key = f"{first_author}@@@{last_author}@@@{title}"

        paper_data_map[key] = {
            "title": title,
            "keywords": str(row["关键字"]),
            "paper journal/conference name": str(row["出版物名称"]) + '(' + str(row['刊物英文名']) + ')',
            "paper subject": str(row["一级学科"]),
            "paper project": str(row["项目来源"]),
            "paper institution": str(row["原始单位"]),
            "pub_year": str(row["发表年度"])
        }


        if not pd.isna(row["关键字"]):
            kw_notna += 1
        else:
            kw_isna += 1


        if first_author == 'none' and last_author == 'none':
            continue
        if first_author != 'none':
            if first_author not in author_paper_map:
                author_paper_map[first_author] = set()
            author_paper_map[first_author].add(key)
        
        if last_author != 'none':
            if last_author not in author_paper_map:
                author_paper_map[last_author] = set()
            author_paper_map[last_author].add(key)

    
    print(f'kw_isna: {kw_isna}, kw_notna: {kw_notna}')
    for author in author_data_map:
        author_data_map[author]['发文总数'] = len(author_paper_map.get(author, []))
    # import pdb; pdb.set_trace()
    return paper_data_map, author_paper_map, author_data_map



# def load_author_data(path: str) -> Dict[str, Dict[str, str]]:
#     '''
#     返回一个字典: author_data_map
#         key 为 author_name，value 为 字典，是作者的各种详细信息
#     '''
#     author_data_df = pd.read_excel(path)

#     author_data_map = dict()

#     for idx, row in tqdm(author_data_df.iterrows(), total=len(author_data_df)):
#         if pd.isna(row['第一作者']) or not wash_author(row['第一作者']):
#             first_author = str(row['第一作者']) + '-' + str(row['第一作者工号'])
#         else:
#             first_author = 'none'
#         if first_author != 'none':
#             cur_value = {
#                     '第一作者单位': row['第一作者单位'],
#                     '第一作者工号': row['第一作者工号'],
#                 }
#             if first_author not in author_data_map:
#                 author_data_map[first_author] = cur_value
#             else:
#                 author_data_map[first_author] = update_dict(author_data_map[first_author], cur_value)
                
        
#         last_author = row['校内通讯作者名']
#         if pd.isna(last_author) or not wash_author(last_author):
#             last_author = str(last_author) + '-' + str(row['校内通讯作者工号'])
#         else:
#             last_author = 'none'
        

def value_is_na(value) -> bool:
    '''
    判断 value 是否为 NaN
    '''
    if pd.isna(value) or '未匹配' in value  or value == 'nan':
        return True
    return False

def update_dict(dic_1: Dict[str, Any], dic_2: Dict[str, Any]) -> Dict[str, Any]:
    '''
    更新字典 dic_1 的值，将 dic_2 的值更新到 dic_1 中
    '''
    for k, v in dic_2.items():
        if k not in dic_1 or value_is_na(dic_1[k]):     # 如果 value 不在或者 value 在但是为nan，才更新
            dic_1[k] = v
    return dic_1
    

def wash_paper(paper_raw) -> bool:
    '''
    清洗论文数据，去除不符合规范的论文
    用在 dataframe 的
    '''
    return True



def wash_author(author_name) -> bool:
    '''
    判断这个作者是否是valid，是的话返回 True，否的话返回 False
    '''
    if not isinstance(author_name, str):
        return False
    if '未匹配' in author_name:
        return False
    return True

# backend\data\2000-2024论文数据 20250214.xlsx
if __name__ == "__main__":
    paper_data_map, author_paper_map, author_data_map = load_paper_data(os.path.join(root_dir, "data/2000-2024论文数据 20250214.xlsx"))
    import pdb; pdb.set_trace()
    
