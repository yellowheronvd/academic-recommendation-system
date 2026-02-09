from fastapi import FastAPI, Request, Form, Cookie
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from fastapi.responses import RedirectResponse
from langchain_core.messages import HumanMessage
from main import AgentState
# 导入StateGraph和编译函数
from main import workflow
import os
import asyncio
import uuid

# 会话存储，用于保存图实例和状态
sessions = {}

class SessionData:
    def __init__(self):
        self.graph = None  # 用于存储图实例
        self.state = None  # 用于存储状态
        self.interrupted = False
        self.graph_instance = None  # 用于存储每个会话的图实例
        self.run_id = None  # 用于存储每个会话的run ID

# 创建 FastAPI 应用实例
app = FastAPI(
    title="学术推荐系统",
    description="基于研究方向或学者姓名的学术推荐系统",
    version="1.0.0"
)

# 设置模板目录
templates = Jinja2Templates(directory="backend/html_templates")

# 静态文件目录（如果需要）
# app.mount("/static", StaticFiles(directory="static"), name="static")

# 主页路=-0978=-
@app.get("/")
async def root(request: Request, session_id: str = Cookie(None)):
    """首页"""
    # 如果没有session_id，创建一个新的
    if not session_id:
        session_id = str(uuid.uuid4())
    
    # 确保session_id在sessions中存在
    if session_id not in sessions:
        sessions[session_id] = SessionData()
        # 为每个会话编译一个图实例
        sessions[session_id].graph_instance = workflow.compile()
        # 为每个会话生成一个唯一的run ID
        sessions[session_id].run_id = str(uuid.uuid4())
    
    response = templates.TemplateResponse(
        "results.html", 
        {
            "request": request,
            "authors": [],
            "chat_history": [
                {"role": "assistant", "content": "Hello! 你可以输入想要查询的学者或者研究领域"}
            ],
            "original_query": "",
            "expanded_query": ""
        }
    )
    
    # 设置session_id cookie
    response.set_cookie(key="session_id", value=session_id, httponly=True)
    return response

# 搜索路由
@app.post("/search")
async def search(request: Request, query: str = Form(...), session_id: str = Cookie(None)):
    """处理搜索请求"""
    # 确保session_id存在
    if not session_id:
        session_id = str(uuid.uuid4())
    
    # 确保session_id在sessions中存在
    if session_id not in sessions:
        sessions[session_id] = SessionData()
    
    session_data = sessions[session_id]
    
    try:
        # 检查是否有现有会话状态
        if session_data.state:
            # 继续当前会话，添加用户输入到状态
            # 保存原始的消息历史
            original_messages = session_data.state.get("messages", [])
            
            # 添加用户输入到消息历史
            new_messages = original_messages + [HumanMessage(content=query)]
            
            # 创建新的状态，保留原始状态的所有信息，只更新消息
            new_state = {
                **session_data.state,
                "messages": new_messages,
                "user_query": query,
                "current_step": "start"  # 重置当前步骤，以便重新路由
            }
            
            # 添加用户输入到聊天历史
            new_state["chat_history"].append({"role": "user", "content": query})
            
            # 使用会话的图实例执行工作流，传递run_id以保持同一个会话
            config = {"run_id": session_data.run_id}
            result = await asyncio.to_thread(session_data.graph_instance.invoke, new_state, config=config)
            
            # 保存结果状态
            session_data.state = result
            # 检查是否需要等待用户输入
            session_data.interrupted = result.get("awaiting_input", False) or result.get("current_step", "").startswith("awaiting_")
        else:
            # 首次请求，创建新的状态
            state = {
                "messages": [HumanMessage(content=query)],
                "user_query": query,
                "route_decision": None,
                "clarification_question": None,
                "retrieved_professors": [],
                "current_step": "start",
                "need_reretrieve": False,
                "query_expansion": None,
                "original_query": None,
                "author_details": [],
                "chat_history": []
            }
            
            # 使用会话的图实例执行工作流，传递run_id以保持同一个会话
            config = {"run_id": session_data.run_id}
            result = await asyncio.to_thread(session_data.graph_instance.invoke, state, config=config)
            
            # 保存结果状态
            session_data.state = result
            # 检查是否需要等待用户输入
            session_data.interrupted = result.get("awaiting_input", False) or result.get("current_step", "").startswith("awaiting_")
        
        # 保存当前状态
        session_data.state = result
        
        # 提取结果
        author_details = result.get("author_details", [])[:10]
        chat_history = result.get("chat_history", [])
        original_query = result.get("original_query", query)
        expanded_query = result.get("query_expansion", "")
        
        # 确保初始欢迎消息始终保留在对话历史中
        initial_welcome = {"role": "assistant", "content": "Hello! 你可以输入想要查询的学者或者研究领域"}
        if not chat_history:
            chat_history = [initial_welcome]
        elif chat_history[0].get("role") != "assistant" or "Hello!" not in chat_history[0].get("content", ""):
            chat_history.insert(0, initial_welcome)
        
        # 构建作者列表
        authors = []
        for author in author_details:
            # 提取相关论文
            related_papers = author.get("related_papers", [])
            papers = []
            for paper in related_papers:
                papers.append({
                    "title": paper.get("title", ""),
                    "desc": paper.get("venue", ""),
                    "keywords": paper.get("keywords", ""),
                    "authors": paper.get("authors", ""),
                    "year": paper.get("publish_time", ""),
                    "venue": paper.get("venue", ""),
                    "similarity_score": paper.get("similarity_score", 0)
                })
            
            # 处理学工号，去除scholar_前缀
            author_id = author.get("id", "")
            if author_id.startswith("scholar_"):
                author_id = author_id.split("scholar_")[1]
            
            authors.append({
                "name": author.get("name", ""),
                "id": author_id,
                "department": author.get("department", ""),
                "paper_count": author.get("total_paper_count", 0),
                "related_paper_count": len(related_papers),
                "llm_explain": author.get("llm_explain", "暂无简介"),
                "search_score": author.get("search_score", 0),
                "papers": papers
            })
        
        # 按相关性分数倒序排列
        authors.sort(key=lambda x: x["search_score"], reverse=True)
        
        # 确保聊天历史不为空
        if not chat_history:
            chat_history = [
                initial_welcome,
                {"role": "user", "content": query},
                {"role": "assistant", "content": "收到！接下来我将为你总结返回的学者和论文的信息，请稍等片刻。"}
            ]
        
        # 移除可能的重复用户消息
        unique_messages = []
        seen_contents = set()
        for msg in chat_history:
            content = msg.get("content", "")
            if not (msg.get("role") == "user" and content in seen_contents):
                unique_messages.append(msg)
                if msg.get("role") == "user":
                    seen_contents.add(content)
        chat_history = unique_messages
        
    except Exception as e:
        authors = []
        initial_welcome = {"role": "assistant", "content": "Hello! 你可以输入想要查询的学者或者研究领域"}
        chat_history = [
            initial_welcome,
            {"role": "user", "content": query},
            {"role": "assistant", "content": f"抱歉，处理您的请求时出现错误：{str(e)}"}
        ]
        original_query = query
        expanded_query = ""
        session_data.interrupted = False
    
    # 渲染模板
    response = templates.TemplateResponse(
        "results.html",
        {
            "request": request,
            "authors": authors,
            "chat_history": chat_history,
            "original_query": original_query,
            "expanded_query": expanded_query
        }
    )
    
    # 设置session_id cookie
    response.set_cookie(key="session_id", value=session_id, httponly=True)
    return response

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "web_app:app",
        host="0.0.0.0",
        port=16787,
        reload=True
    )
