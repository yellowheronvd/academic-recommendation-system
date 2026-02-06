import threading
import time
import socket
import json
import numpy as np

from flask import Flask, render_template, request, jsonify

import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

from flask import Flask, render_template, request, jsonify
from academic_paper_search import paper_search
from academic_author_search import author_search
from llm_explain import llm_explain

# 自定义JSON编码器，处理NumPy类型
class NumpyJSONEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer, np.int32, np.int64)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float32, np.float64)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.bool_):
            return bool(obj)
        return super().default(obj)

# 辅助函数：确保数据可JSON序列化
def ensure_json_serializable(data):
    """递归转换NumPy类型为Python原生类型"""
    if isinstance(data, dict):
        return {k: ensure_json_serializable(v) for k, v in data.items()}
    elif isinstance(data, list):
        return [ensure_json_serializable(item) for item in data]
    elif isinstance(data, (np.integer, np.int32, np.int64)):
        return int(data)
    elif isinstance(data, (np.floating, np.float32, np.float64)):
        return float(data)
    elif isinstance(data, np.ndarray):
        return data.tolist()
    elif isinstance(data, np.bool_):
        return bool(data)
    else:
        return data

# 修改AuthorQuery类以处理数据类型转换
class SerializableAuthorQuery:
    def __init__(self, use_llm_expand=True):
        self.author_query = AuthorQuery(use_llm_expand=use_llm_expand)
    
    def main_query_author(self, queries, top_k=50):
        result = self.author_query.main_query_author(queries, top_k)
        return ensure_json_serializable(result)
    
    def main_author_search_by_name(self, query):
        result = self.author_query.main_author_search_by_name(query)
        return ensure_json_serializable(result)
    
    def main_search_similar_author(self, author_id):
        result = self.author_query.main_search_similar_author(author_id)
        return ensure_json_serializable(result)

# 初始化查询对象
authorQuery = SerializableAuthorQuery(use_llm_expand=True)

app = Flask(__name__, template_folder='html_templates')

# 设置自定义JSON编码器
app.json_encoder = NumpyJSONEncoder

root_dir = r'D:\xiongyc\Concept_Author_Retrieve\backend'

# 渲染搜索页面
@app.route('/')
def index():
    return render_template('index.html')

# 提供搜索结果页面
@app.route('/results')
def results():
    query = request.args.get('query', '').strip()
    search_type = request.args.get('type', 'field')  # 默认为研究领域检索

    if not query:
        return "查询内容为空", 400
    return render_template('results.html', type=search_type, query=query)

# 处理搜索请求
@app.route('/api/filed_search', methods=['GET'])
def search():
    query = request.args.get('query')  # 获取查询参数
    if not query:
        return jsonify({'error': '没有提供搜索内容'}), 400
    print('got search request of query:', query)
    result = authorQuery.main_query_author([query], top_k=50)  # 调用查询函数
    return jsonify(result)  # 返回 JSON 结果

@app.route('/api/author_candidates', methods=['GET'])
def author_candidates():
    '''
    获取作者候选列表
    '''
    query = request.args.get('query')
    if not query:
        return jsonify({'error': '没有提供搜索内容'}), 400 
    # 调用查询函数
    result = authorQuery.main_author_search_by_name(query)
    return jsonify(result)  # 返回 JSON 结果

@app.route('/api/searchAuthor', methods=['GET'])
def search_author():
    '''
    根据作者检索论文
    '''
    author_id = request.args.get('author_id')
    if not author_id:
        return jsonify({'error': '没有提供搜索内容'}), 400 
    # 调用查询函数
    result = authorQuery.main_search_similar_author(author_id)
    return jsonify(result)
    
# 处理加载的log
@app.route('/log', methods=['POST'])
def log_request():
    log_data = request.data.decode('utf-8')  # 获取请求数据
    log_data = log_data.strip() + '\n'
    with open('time_use.log', 'a', encoding='utf-8') as log_file:
        log_file.write(log_data)  # 追加写入日志文件
    return "Logged successfully", 200

@app.route('/explainAuthor', methods=['POST'])
def explain():
    '''
    调用 llm 进行评估
    '''
    data = request.json
    query = data['query']
    paperlist = data['paper_list']
    rank = data['rank']
    user_call = data['user_call']
    
    res = llm_explain(query, paperlist, rank, user_call)
    return {'details': res}, 200

def send_tcp_messages():
    """Background thread function to send TCP messages periodically"""
    while True:
        try:
            # Create socket and send message
            client_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            client_socket.connect(("68.64.176.150", 17973))  # Target server
            
            message = f"Server is running"
            client_socket.send(message.encode('utf-8'))
            
            # Optionally receive response
            response = client_socket.recv(1024)
            print(f"TCP Response: {response.decode('utf-8')}, time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
            
            client_socket.close()
            
        except Exception as e:
            print(f"TCP send error: {e}")
        
        # Wait 30 minutes before next message
        time.sleep(30*60)

if __name__ == '__main__':
    tcp_thread = threading.Thread(target=send_tcp_messages)
    tcp_thread.daemon = True  # Dies when main thread dies
    tcp_thread.start()

    # debug = True
    debug = False
    app.run(debug=debug, host='0.0.0.0', port=16787, threaded=True)