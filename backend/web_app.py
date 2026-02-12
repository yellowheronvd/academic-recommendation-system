from fastapi import FastAPI, Request, Form, Cookie
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from fastapi.responses import RedirectResponse, StreamingResponse
from langchain_core.messages import HumanMessage
from langgraph.types import Command
import json
import os
import asyncio
import uuid

# 导入LangGraph应用实例
from agent import app as langgraph_app

# 会话存储，用于保存图实例和状态
sessions = {}

class SessionData:
    def __init__(self):
        self.state = None  # 用于存储状态
        self.interrupted = False
        self.thread_id = None  # 用于存储每个会话的thread ID
        self.current_node = None  # 用于存储当前节点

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

# 主页路由
@app.get("/")
async def root(request: Request, session_id: str = Cookie(None)):
    """首页"""
    # 如果没有session_id，创建一个新的
    if not session_id:
        session_id = str(uuid.uuid4())
    
    # 确保session_id在sessions中存在
    if session_id not in sessions:
        sessions[session_id] = SessionData()
        # 为每个会话生成一个唯一的thread ID
        sessions[session_id].thread_id = str(uuid.uuid4())
    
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

# 流式搜索路由
@app.post("/search/stream")
async def search_stream(query: str = Form(...), session_id: str = Cookie(None)):
    """处理流式搜索请求"""
    # 确保session_id存在
    if not session_id:
        session_id = str(uuid.uuid4())
    
    # 确保session_id在sessions中存在
    if session_id not in sessions:
        sessions[session_id] = SessionData()
        sessions[session_id].thread_id = str(uuid.uuid4())
    
    session_data = sessions[session_id]
    
    async def generate_stream():
        try:
            # 构建初始状态
            initial_state = {
                "conversation": {
                    "messages": [HumanMessage(content=query)],
                    "current_step": None,
                    "original_query": None,
                    "query_expansion": None,
                    "progress": None
                },
                "route": {
                    "route_decision": None
                },
                "search": {
                    "author_details": [],
                    "candidates": [],
                    "need_selection": False
                },
                "author": {
                    "name": None,
                    "id": None
                }
            }
            
            # 配置
            config = {"configurable": {"thread_id": session_data.thread_id}}
            
            # 流式执行
            for event in langgraph_app.stream(initial_state, config=config, stream_mode="updates"):
                for node_name, node_updates in event.items():
                    # 发送进度更新
                    if "conversation" in node_updates and "progress" in node_updates["conversation"]:
                        progress = node_updates["conversation"]["progress"]
                        data = {
                            "type": "progress",
                            "node": node_name,
                            "progress": progress
                        }
                        yield f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
                        await asyncio.sleep(0.1)
                    
                    # 处理中断
                    if "__interrupt__" in node_updates:
                        data = {
                            "type": "interrupt",
                            "node": node_name,
                            "interrupt": node_updates["__interrupt__"]
                        }
                        yield f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
                        await asyncio.sleep(0.1)
                    
                    # 保存当前状态
                    if "conversation" in node_updates:
                        if session_data.state is None:
                            session_data.state = {}
                        if "conversation" not in session_data.state:
                            session_data.state["conversation"] = {}
                        session_data.state["conversation"].update(node_updates["conversation"])
                    
                    # 保存其他状态
                    if "route" in node_updates:
                        if session_data.state is None:
                            session_data.state = {}
                        if "route" not in session_data.state:
                            session_data.state["route"] = {}
                        session_data.state["route"].update(node_updates["route"])
                    
                    if "search" in node_updates:
                        if session_data.state is None:
                            session_data.state = {}
                        if "search" not in session_data.state:
                            session_data.state["search"] = {}
                        session_data.state["search"].update(node_updates["search"])
                    
                    if "author" in node_updates:
                        if session_data.state is None:
                            session_data.state = {}
                        if "author" not in session_data.state:
                            session_data.state["author"] = {}
                        session_data.state["author"].update(node_updates["author"])
                    
                    session_data.current_node = node_name
            
            # 发送完成信号
            data = {
                "type": "complete",
                "state": session_data.state
            }
            yield f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
        except Exception as e:
            data = {
                "type": "error",
                "message": str(e)
            }
            yield f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
    
    return StreamingResponse(
        generate_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )

# 恢复中断的对话
@app.post("/resume/stream")
async def resume_stream(query: str = Form(...), session_id: str = Cookie(None)):
    """恢复中断的对话"""
    # 确保session_id存在
    if not session_id or session_id not in sessions:
        return {"error": "会话不存在"}
    
    session_data = sessions[session_id]
    
    async def generate_stream():
        try:
            # 配置
            config = {"configurable": {"thread_id": session_data.thread_id}}
            
            # 流式执行
            for event in langgraph_app.stream(Command(resume=query), config=config, stream_mode="updates"):
                for node_name, node_updates in event.items():
                    # 发送进度更新
                    if "conversation" in node_updates and "progress" in node_updates["conversation"]:
                        progress = node_updates["conversation"]["progress"]
                        data = {
                            "type": "progress",
                            "node": node_name,
                            "progress": progress
                        }
                        yield f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
                        await asyncio.sleep(0.1)
                    
                    # 处理中断
                    if "__interrupt__" in node_updates:
                        data = {
                            "type": "interrupt",
                            "node": node_name,
                            "interrupt": node_updates["__interrupt__"]
                        }
                        yield f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
                        await asyncio.sleep(0.1)
                    
                    # 更新状态
                    if "conversation" in node_updates:
                        if session_data.state is None:
                            session_data.state = {}
                        if "conversation" not in session_data.state:
                            session_data.state["conversation"] = {}
                        session_data.state["conversation"].update(node_updates["conversation"])
                    
                    session_data.current_node = node_name
            
            # 发送完成信号
            data = {
                "type": "complete",
                "state": session_data.state
            }
            yield f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
        except Exception as e:
            data = {
                "type": "error",
                "message": str(e)
            }
            yield f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
    
    return StreamingResponse(
        generate_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )

# 新对话路由
@app.post("/new_chat")
async def new_chat(session_id: str = Cookie(None)):
    """开始新对话"""
    # 确保session_id存在
    if not session_id:
        session_id = str(uuid.uuid4())
    
    # 重置会话状态
    sessions[session_id] = SessionData()
    sessions[session_id].thread_id = str(uuid.uuid4())
    
    return {"success": True, "message": "新对话已开始"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "web_app:app",
        host="0.0.0.0",
        port=16787,
        reload=True
    )
