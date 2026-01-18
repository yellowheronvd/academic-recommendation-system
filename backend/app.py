
import threading
import time
import socket

from flask import Flask, render_template, request, jsonify

import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

from flask import Flask, render_template, request, jsonify
from query_author import AuthorQuery
from ollama_manage import llm_explain
authorQuery = AuthorQuery(use_llm_expand = True)   # DEBUG 暂时拿掉了


app = Flask(__name__, template_folder='html_templates')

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
    return render_template('results.html', type=search_type, query=query)  # 返回搜索结果页面
    # if search_type == 'field':
    #     # 调用研究领域相关的检索逻辑
        
    # elif search_type == 'author':
    #     # 调用作者相关的检索逻辑
    #     results = search_by_author(query)
    # else:
    #     return "未知的检索类型", 400

    


# # 处理搜索请求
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
    # import pdb; pdb.set_trace()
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
    app.run(debug=debug, host='0.0.0.0', port=16787, threaded=True)  #  本地测试
