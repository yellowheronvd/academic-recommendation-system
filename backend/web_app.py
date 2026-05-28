from fastapi import FastAPI, Request, Form, Cookie
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from fastapi.responses import RedirectResponse, StreamingResponse, JSONResponse
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langgraph.types import Command
import json
import os
import asyncio
import uuid
import time
from datetime import datetime

try:
    import openpyxl
    from openpyxl import Workbook
    from openpyxl.styles import Font, Alignment, PatternFill
    EXCEL_AVAILABLE = True
except ImportError:
    EXCEL_AVAILABLE = False

# 导入LangGraph应用实例
from agent import app as langgraph_app

# 导入智能代理引擎
from intelligent_agent import create_agent_engine, create_async_agent_engine

def serialize_state(state):
    """将状态转换为可JSON序列化的格式"""
    if state is None:
        return None
    
    serialized = {}
    for key, value in state.items():
        if key == "conversation" and isinstance(value, dict):
            serialized[key] = {}
            for conv_key, conv_value in value.items():
                if conv_key == "messages" and isinstance(conv_value, list):
                    # 将消息对象转换为字典
                    serialized[key][conv_key] = []
                    for msg in conv_value:
                        if isinstance(msg, (HumanMessage, AIMessage, SystemMessage)):
                            serialized[key][conv_key].append({
                                "type": msg.__class__.__name__,
                                "content": msg.content
                            })
                        else:
                            serialized[key][conv_key].append(str(msg))
                else:
                    serialized[key][conv_key] = conv_value
        else:
            serialized[key] = value
    
    return serialized


def map_author_for_frontend(author: dict) -> dict:
    """将后端作者数据映射为前端模板期望的字段名和结构。"""
    # 有些后端字段名不一致，统一到前端期望的字段
    mapped = {}
    mapped['name'] = author.get('name') or author.get('姓名') or ''
    # id 可能已经没有前缀，也可能是 scholar_xxx 格式
    raw_id = author.get('id') or author.get('scholar_id') or ''
    if isinstance(raw_id, str) and raw_id.startswith('scholar_'):
        mapped['id'] = raw_id.split('scholar_')[-1]
    else:
        mapped['id'] = raw_id
    mapped['department'] = author.get('department') or ''
    # search_score 可能为字符串或数字
    try:
        mapped['search_score'] = float(author.get('search_score') or author.get('score') or 0)
    except Exception:
        mapped['search_score'] = 0.0
    # 总论文数与匹配到的相关论文数
    mapped['paper_count'] = author.get('total_paper_count') or author.get('paper_count') or author.get('paper_count_in_results') or 0
    related_papers = author.get('related_papers') or author.get('papers') or []
    mapped['related_paper_count'] = len(related_papers)
    mapped['llm_explain'] = author.get('llm_explain') or author.get('explain') or ''
    # map papers
    papers = []
    for p in related_papers:
        paper = {}
        paper['title'] = p.get('title') or ''
        paper['authors'] = p.get('authors') or p.get('original_authors') or ''
        # year 可能存储在 publish_time 字段
        pub = p.get('publish_time') or p.get('year') or ''
        paper['year'] = str(pub)
        paper['similarity_score'] = p.get('similarity_score') or p.get('similarity') or 0
        paper['keywords'] = p.get('keywords') or ''
        paper['venue'] = p.get('venue') or ''
        papers.append(paper)
    mapped['papers'] = papers
    return mapped

def display_tool_name(tool_name: str) -> str:
    """Normalize internal tool names before showing them in the UI."""
    return "author_search" if tool_name == "batch_author_search" else tool_name

# 会话存储，用于保存图实例和状态
sessions = {}

class SessionData:
    def __init__(self):
        self.state = None  # 用于存储状态
        self.interrupted = False
        self.thread_id = None  # 用于存储每个会话的thread ID
        self.current_node = None  # 用于存储当前节点
        self.conversation_history = []  # 用于存储对话历史
        self.memory = {
            "summary": "",
            "summarized_count": 0,
            "fidelity": "high",
            "updated_at": None,
            "summary_version": 0
        }
        # 记录上次发送的 SSE 内容，防止重复发送
        self.last_sent = {
            "message": None,
            "progress": None,
            "query_expansion": None,
            "authors": None
        }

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
                {"role": "assistant", "content": "Hello! 点击右上角的问号可以查看使用说明，你可以输入想要查询的学者或者研究领域"}
            ],
            "original_query": "",
            "expanded_query": ""
        }
    )
    
    # 设置session_id cookie
    response.set_cookie(key="session_id", value=session_id, httponly=True)
    return response

# 智能代理页面路由
@app.get("/intelligent")
async def intelligent_page(request: Request, session_id: str = Cookie(None)):
    """智能代理页面"""
    # 如果没有session_id，创建一个新的
    if not session_id:
        session_id = str(uuid.uuid4())
    
    # 确保session_id在sessions中存在
    if session_id not in sessions:
        sessions[session_id] = SessionData()
        sessions[session_id].thread_id = str(uuid.uuid4())
    
    response = templates.TemplateResponse(
        "intelligent.html", 
        {
            "request": request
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
                    "llm_author_details": [],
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
                        try:
                            prog_key = json.dumps(progress, ensure_ascii=False)
                            if session_data.last_sent.get("progress") != prog_key:
                                yield f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
                                session_data.last_sent["progress"] = prog_key
                            await asyncio.sleep(0.1)
                        except BrokenPipeError:
                            # 前端断开连接，停止发送
                            return
                        except Exception:
                            # 其他错误，继续执行
                            pass

                    # 如果当前节点是 generate_response_node，但 node_updates 没有 progress，主动发送进度提示
                    try:
                        if node_name == "generate_response_node":
                            has_progress_in_updates = "conversation" in node_updates and "progress" in node_updates.get("conversation", {})
                            default_progress = {"step": "generate_response_node", "status": "processing", "message": "正在生成推荐响应...", "data": {"author_count": None}}
                            prog_key = json.dumps(default_progress["message"], ensure_ascii=False)
                            if (not has_progress_in_updates) and session_data.last_sent.get("progress") != prog_key:
                                payload = json.dumps({"type": "progress", "node": node_name, "progress": default_progress}, ensure_ascii=False)
                                yield f"data: {payload}\n\n"
                                session_data.last_sent["progress"] = prog_key
                            await asyncio.sleep(0.1)
                    except BrokenPipeError:
                        return
                    except Exception:
                        pass

                    # 如果当前节点是 generate_response_node，但 node_updates 没有 progress，主动发送进度提示
                    try:
                        if node_name == "generate_response_node":
                            # 若 node_updates 中无 progress 或未发送过相同内容，则发送默认进度
                            has_progress_in_updates = "conversation" in node_updates and "progress" in node_updates.get("conversation", {})
                            default_progress = {"step": "generate_response_node", "status": "processing", "message": "正在生成推荐响应...", "data": {"author_count": None}}
                            prog_key = json.dumps(default_progress["message"], ensure_ascii=False)
                            if (not has_progress_in_updates) and session_data.last_sent.get("progress") != prog_key:
                                payload = json.dumps({"type": "progress", "node": node_name, "progress": default_progress}, ensure_ascii=False)
                                yield f"data: {payload}\n\n"
                                session_data.last_sent["progress"] = prog_key
                                await asyncio.sleep(0.1)
                    except BrokenPipeError:
                        return
                    except Exception:
                        pass
                    
                    # 发送消息更新
                    if "conversation" in node_updates and "messages" in node_updates["conversation"]:
                        messages = node_updates["conversation"]["messages"]
                        # 只发送最新的消息
                        if messages:
                            latest_msg = messages[-1]
                            if isinstance(latest_msg, (HumanMessage, AIMessage, SystemMessage)):
                                msg_data = {
                                    "type": "message",
                                    "node": node_name,
                                    "message": {
                                        "type": latest_msg.__class__.__name__,
                                        "content": latest_msg.content
                                    }
                                }
                            else:
                                msg_data = {
                                    "type": "message",
                                    "node": node_name,
                                    "message": {
                                        "type": type(latest_msg).__name__,
                                        "content": str(latest_msg)
                                    }
                                }
                            try:
                                msg_key = (msg_data["message"]["type"], msg_data["message"]["content"])
                                if session_data.last_sent.get("message") != msg_key:
                                    yield f"data: {json.dumps(msg_data, ensure_ascii=False)}\n\n"
                                    session_data.last_sent["message"] = msg_key
                                await asyncio.sleep(0.1)
                            except BrokenPipeError:
                                # 前端断开连接，停止发送
                                return
                            except Exception:
                                # 其他错误，继续执行
                                pass
                    
                    # 处理中断
                    if "__interrupt__" in node_updates:
                        data = {
                            "type": "interrupt",
                            "node": node_name,
                            "interrupt": node_updates["__interrupt__"]
                        }
                        try:
                            yield f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
                            await asyncio.sleep(0.1)
                        except BrokenPipeError:
                            # 前端断开连接，停止发送
                            return
                        except Exception:
                            # 其他错误，继续执行
                            pass
                    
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
                    
                    # 主动检查并发送会话状态（最新消息、进度、查询扩展和作者结果）
                    # 因为当使用 Command 或某些节点时，状态更新可能不会包含在 node_updates 中
                    if session_data.state:
                        # 发送最新消息（如果有）
                        conv = session_data.state.get("conversation", {})
                        messages = conv.get("messages", [])
                        if messages:
                            latest_msg = messages[-1]
                            if isinstance(latest_msg, (HumanMessage, AIMessage, SystemMessage)):
                                msg_payload = {
                                    "type": "message",
                                    "node": node_name,
                                    "message": {
                                        "type": latest_msg.__class__.__name__,
                                        "content": latest_msg.content
                                    }
                                }
                            else:
                                msg_payload = {
                                    "type": "message",
                                    "node": node_name,
                                    "message": {
                                        "type": type(latest_msg).__name__,
                                        "content": str(latest_msg)
                                    }
                                }
                            try:
                                msg_key = (msg_payload["message"]["type"], msg_payload["message"]["content"])
                                if session_data.last_sent.get("message") != msg_key:
                                    yield f"data: {json.dumps(msg_payload, ensure_ascii=False)}\n\n"
                                    session_data.last_sent["message"] = msg_key
                                await asyncio.sleep(0.1)
                            except BrokenPipeError:
                                return
                            except Exception:
                                pass

                        # 发送进度（如果有）
                        progress = conv.get("progress")
                        if progress is not None:
                            prog_payload = {
                                "type": "progress",
                                "node": node_name,
                                "progress": progress
                            }
                            try:
                                prog_key = json.dumps(progress, ensure_ascii=False)
                                if session_data.last_sent.get("progress") != prog_key:
                                    yield f"data: {json.dumps(prog_payload, ensure_ascii=False)}\n\n"
                                    session_data.last_sent["progress"] = prog_key
                                await asyncio.sleep(0.1)
                            except BrokenPipeError:
                                return
                            except Exception:
                                pass

                        # 检查查询扩展
                        if "query_expansion" in conv or "original_query" in conv:
                            query_exp_data = {
                                "type": "query_expansion",
                                "original_query": conv.get("original_query", ""),
                                "expanded_query": conv.get("query_expansion", "")
                            }
                            try:
                                qkey = (query_exp_data["original_query"], query_exp_data["expanded_query"])
                                if session_data.last_sent.get("query_expansion") != qkey:
                                    yield f"data: {json.dumps(query_exp_data, ensure_ascii=False)}\n\n"
                                    session_data.last_sent["query_expansion"] = qkey
                                await asyncio.sleep(0.1)
                            except BrokenPipeError:
                                return
                            except Exception:
                                pass

                        # 检查作者结果
                        search_state = session_data.state.get("search", {})
                        if search_state.get("author_details"):
                            raw_authors = search_state.get("author_details", [])[:100]
                            authors_list = [map_author_for_frontend(a) for a in raw_authors]
                            route_state = session_data.state.get("route", {})
                            authors_data = {
                                "type": "author_results",
                                "authors": authors_list,
                                "route_decision": route_state.get("route_decision")
                            }
                            try:
                                authors_key = json.dumps(authors_list, ensure_ascii=False)
                                if session_data.last_sent.get("authors") != authors_key:
                                    yield f"data: {json.dumps(authors_data, ensure_ascii=False)}\n\n"
                                    session_data.last_sent["authors"] = authors_key
                                await asyncio.sleep(0.1)
                            except BrokenPipeError:
                                return
                            except Exception:
                                pass
            
            # 发送完成信号
            data = {
                "type": "complete",
                "state": serialize_state(session_data.state)
            }
            try:
                yield f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
            except BrokenPipeError:
                # 前端断开连接，停止发送
                return
            except Exception:
                # 其他错误，继续执行
                pass
        except Exception as e:
            data = {
                "type": "error",
                "message": str(e)
            }
            try:
                yield f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
            except BrokenPipeError:
                # 前端断开连接，停止发送
                return
            except Exception:
                # 其他错误，继续执行
                pass
    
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
                        try:
                            prog_key = json.dumps(progress, ensure_ascii=False)
                            if session_data.last_sent.get("progress") != prog_key:
                                yield f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
                                session_data.last_sent["progress"] = prog_key
                            await asyncio.sleep(0.1)
                        except BrokenPipeError:
                            # 前端断开连接，停止发送
                            return
                        except Exception:
                            # 其他错误，继续执行
                            pass
                    
                    # 发送消息更新
                    if "conversation" in node_updates and "messages" in node_updates["conversation"]:
                        messages = node_updates["conversation"]["messages"]
                        # 只发送最新的消息
                        if messages:
                            latest_msg = messages[-1]
                            if isinstance(latest_msg, (HumanMessage, AIMessage, SystemMessage)):
                                msg_data = {
                                    "type": "message",
                                    "node": node_name,
                                    "message": {
                                        "type": latest_msg.__class__.__name__,
                                        "content": latest_msg.content
                                    }
                                }
                            else:
                                msg_data = {
                                    "type": "message",
                                    "node": node_name,
                                    "message": {
                                        "type": type(latest_msg).__name__,
                                        "content": str(latest_msg)
                                    }
                                }
                            try:
                                msg_key = (msg_data["message"]["type"], msg_data["message"]["content"])
                                if session_data.last_sent.get("message") != msg_key:
                                    yield f"data: {json.dumps(msg_data, ensure_ascii=False)}\n\n"
                                    session_data.last_sent["message"] = msg_key
                                await asyncio.sleep(0.1)
                            except BrokenPipeError:
                                # 前端断开连接，停止发送
                                return
                            except Exception:
                                # 其他错误，继续执行
                                pass
                    
                    # 处理中断
                    if "__interrupt__" in node_updates:
                        data = {
                            "type": "interrupt",
                            "node": node_name,
                            "interrupt": node_updates["__interrupt__"]
                        }
                        try:
                            yield f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
                            await asyncio.sleep(0.1)
                        except BrokenPipeError:
                            # 前端断开连接，停止发送
                            return
                        except Exception:
                            # 其他错误，继续执行
                            pass
                    
                    # 更新状态
                    if "conversation" in node_updates:
                        if session_data.state is None:
                            session_data.state = {}
                        if "conversation" not in session_data.state:
                            session_data.state["conversation"] = {}
                        session_data.state["conversation"].update(node_updates["conversation"])
                    
                    # 保存搜索状态
                    if "search" in node_updates:
                        if session_data.state is None:
                            session_data.state = {}
                        if "search" not in session_data.state:
                            session_data.state["search"] = {}
                        session_data.state["search"].update(node_updates["search"])
                    
                    session_data.current_node = node_name
                    
                    # 主动检查并发送会话状态（最新消息、进度、查询扩展和作者结果）
                    # 因为当使用 Command 或某些节点时，状态更新可能不会包含在 node_updates 中
                    if session_data.state:
                        # 发送最新消息（如果有）
                        conv = session_data.state.get("conversation", {})
                        messages = conv.get("messages", [])
                        if messages:
                            latest_msg = messages[-1]
                            if isinstance(latest_msg, (HumanMessage, AIMessage, SystemMessage)):
                                msg_payload = {
                                    "type": "message",
                                    "node": node_name,
                                    "message": {
                                        "type": latest_msg.__class__.__name__,
                                        "content": latest_msg.content
                                    }
                                }
                            else:
                                msg_payload = {
                                    "type": "message",
                                    "node": node_name,
                                    "message": {
                                        "type": type(latest_msg).__name__,
                                        "content": str(latest_msg)
                                    }
                                }
                            try:
                                msg_key = (msg_payload["message"]["type"], msg_payload["message"]["content"])
                                if session_data.last_sent.get("message") != msg_key:
                                    yield f"data: {json.dumps(msg_payload, ensure_ascii=False)}\n\n"
                                    session_data.last_sent["message"] = msg_key
                                await asyncio.sleep(0.1)
                            except BrokenPipeError:
                                return
                            except Exception:
                                pass

                        # 发送进度（如果有）
                        progress = conv.get("progress")
                        if progress is not None:
                            prog_payload = {
                                "type": "progress",
                                "node": node_name,
                                "progress": progress
                            }
                            try:
                                prog_key = json.dumps(progress, ensure_ascii=False)
                                if session_data.last_sent.get("progress") != prog_key:
                                    yield f"data: {json.dumps(prog_payload, ensure_ascii=False)}\n\n"
                                    session_data.last_sent["progress"] = prog_key
                                await asyncio.sleep(0.1)
                            except BrokenPipeError:
                                return
                            except Exception:
                                pass

                        # 检查查询扩展
                        if "query_expansion" in conv or "original_query" in conv:
                            query_exp_data = {
                                "type": "query_expansion",
                                "original_query": conv.get("original_query", ""),
                                "expanded_query": conv.get("query_expansion", "")
                            }
                            try:
                                qkey = (query_exp_data["original_query"], query_exp_data["expanded_query"])
                                if session_data.last_sent.get("query_expansion") != qkey:
                                    yield f"data: {json.dumps(query_exp_data, ensure_ascii=False)}\n\n"
                                    session_data.last_sent["query_expansion"] = qkey
                                await asyncio.sleep(0.1)
                            except BrokenPipeError:
                                return
                            except Exception:
                                pass

                        # 检查作者结果
                        search_state = session_data.state.get("search", {})
                        if search_state.get("author_details"):
                            raw_authors = search_state.get("author_details", [])[:100]
                            authors_list = [map_author_for_frontend(a) for a in raw_authors]
                            route_state = session_data.state.get("route", {})
                            authors_data = {
                                "type": "author_results",
                                "authors": authors_list,
                                "route_decision": route_state.get("route_decision")
                            }
                            try:
                                authors_key = json.dumps(authors_list, ensure_ascii=False)
                                if session_data.last_sent.get("authors") != authors_key:
                                    yield f"data: {json.dumps(authors_data, ensure_ascii=False)}\n\n"
                                    session_data.last_sent["authors"] = authors_key
                                await asyncio.sleep(0.1)
                            except BrokenPipeError:
                                return
                            except Exception:
                                pass
            
            # 发送完成信号
            data = {
                "type": "complete",
                "state": serialize_state(session_data.state)
            }
            try:
                yield f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
            except BrokenPipeError:
                # 前端断开连接，停止发送
                return
            except Exception:
                # 其他错误，继续执行
                pass
        except Exception as e:
            data = {
                "type": "error",
                "message": str(e)
            }
            try:
                yield f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
            except BrokenPipeError:
                # 前端断开连接，停止发送
                return
            except Exception:
                # 其他错误，继续执行
                pass
    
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

# 智能代理流式搜索路由
@app.post("/intelligent/search/stream")
async def intelligent_search_stream(query: str = Form(...), session_id: str = Form(...)):
    """处理智能代理的流式搜索请求"""
    import os
    import json
    
    # 确保 session_id 存在
    if not session_id:
        session_id = str(uuid.uuid4())
    
    # 确保 session_id 在 sessions 中存在
    if session_id not in sessions:
        # 创建新的 SessionData
        sessions[session_id] = SessionData()
        sessions[session_id].thread_id = str(uuid.uuid4())
        
        # 尝试从文件加载历史会话
        session_file_path = os.path.join("storage", "sessions", f"{session_id}.json")
        if os.path.exists(session_file_path):
            try:
                with open(session_file_path, 'r', encoding='utf-8') as f:
                    session_data_from_file = json.load(f)
                    # 恢复对话历史
                    history = session_data_from_file.get("messages", session_data_from_file.get("conversation_history", []))
                    sessions[session_id].conversation_history = history
                    sessions[session_id].memory = session_data_from_file.get("memory", sessions[session_id].memory)
                    print(f"Loaded {len(history)} messages from session file")
            except Exception as e:
                print(f"Failed to load session from file: {e}")
    
    session_data = sessions[session_id]
    
    async def generate_stream():
        request_started_at = time.perf_counter()
        elapsed_ms = None

        try:
            # 创建异步智能代理引擎
            engine = await create_async_agent_engine()
            
            # 创建一个队列来处理实时事件
            event_queue = asyncio.Queue()
            
            async def callback(step):
                """异步回调函数，将步骤添加到队列"""
                # 检查是否被中断
                if session_data.interrupted:
                    return
                await event_queue.put(step)
            
            # 启动异步智能代理执行
            state = None
            
            # 在后台任务中运行智能代理
            async def run_agent():
                nonlocal state, elapsed_ms
                try:
                    # 在执行前先将用户查询添加到对话历史中，确保上下文完整
                    session_data.conversation_history.append({"role": "user", "content": query})
                    
                    # Compress older turns before building the model context.
                    session_data.memory = await engine.compact_memory(
                        session_data.conversation_history,
                        session_data.memory
                    )
                    
                    # 使用会话中的对话历史作为上下文
                    llm_context = session_data.conversation_history
                    state = await engine.execute(
                        query,
                        llm_context=llm_context,
                        memory=session_data.memory,
                        callback=callback
                    )
                except Exception as e:
                    print(f"Agent execution error: {e}")
                    import traceback
                    traceback.print_exc()  # 打印完整错误堆栈
                    # 设置一个错误状态，便于后续处理
                    state = {
                        'final_answer': f"系统错误：{str(e)}",
                        'is_complete': True,
                        'round_steps': [],
                        'error': str(e)
                    }
                finally:
                    elapsed_ms = int((time.perf_counter() - request_started_at) * 1000)
                    # 执行完成后发送 None 作为结束信号
                    if not session_data.interrupted:
                        await event_queue.put(None)
                    
                    # 无论是否中断，都保存已生成的结果
                    if state:
                        # 构建简洁的助手响应数据
                        assistant_message = {
                            "role": "assistant",
                            "content": "",  # 始终保存最终回答
                            "elapsed_ms": elapsed_ms,
                            "steps": []  # 所有步骤（思考、工具调用、反思）
                        }
                        
                        # 从 state 中提取响应信息
                        if state.get('final_answer'):
                            final_answer = state['final_answer']
                            # 始终保存最终回答，因为它是必要的
                            assistant_message["content"] = final_answer
                        else:
                            # 输出详细的调试信息
                            print(f"[ERROR] state is None or final_answer is empty")
                            print(f"state: {state}")
                            if state:
                                print(f"state keys: {state.keys()}")
                                print(f"state.is_complete: {state.get('is_complete')}")
                                print(f"state.round_steps: {len(state.get('round_steps', []))}")
                            assistant_message["content"] = "抱歉，未能生成有效的回答。"
                            
                        # 提取所有步骤，按正确的顺序：思考 → 工具调用 → 反思
                        if state.get('round_steps'):
                            for step in state['round_steps']:
                                # 1. 如果有思考，先添加思考步骤
                                if step.get('thought'):
                                    assistant_message["steps"].append({
                                        "type": "thought",
                                        "content": step['thought'],
                                        "iteration": step.get('iteration', 0),
                                        "timestamp": step.get('timestamp')
                                    })
                                
                                # 2. 如果有工具调用，为每个工具调用创建独立的步骤
                                if step.get('tool_calls'):
                                    for tc in step['tool_calls']:
                                        # 工具调用步骤
                                        assistant_message["steps"].append({
                                            "type": "tool_call",
                                            "name": tc.get('name', 'Unknown'),
                                            "args": tc.get('args', {}),
                                            "result": tc.get('result', {}).get('output', ''),
                                            "iteration": step.get('iteration', 0),
                                            "timestamp": step.get('timestamp')
                                        })
                                        
                                        # 如果有反思，添加反思步骤
                                        if tc.get('reflection'):
                                            assistant_message["steps"].append({
                                                "type": "reflection",
                                                "content": tc['reflection'],
                                                "iteration": step.get('iteration', 0),
                                                "timestamp": step.get('timestamp')
                                            })
                        
                        # 添加到对话历史
                        session_data.conversation_history.append(assistant_message)
                        session_data.memory = await engine.compact_memory(
                            session_data.conversation_history,
                            session_data.memory
                        )
                        
                        # 将完整的会话历史保存到文件
                        import json
                        import os
                        session_file_path = os.path.join("storage", "sessions", f"{session_id}.json")
                        
                        # 准备要保存的数据（简化结构）
                        session_data_to_save = {
                            "session_id": session_id,
                            "updated_at": str(datetime.now()),  # 只保存更新时间
                            "messages": session_data.conversation_history,  # 简化字段名
                            "memory": session_data.memory
                        }
                        
                        try:
                            # 确保目录存在
                            os.makedirs(os.path.dirname(session_file_path), exist_ok=True)
                            
                            # 保存到文件
                            with open(session_file_path, 'w', encoding='utf-8') as f:
                                json.dump(session_data_to_save, f, ensure_ascii=False, indent=2)
                        except Exception as file_error:
                            print(f"Failed to save session to file: {file_error}")
                
                # 记录状态到日志文件，便于追踪问题
                import json
                import os
                
                log_entry = {
                    "timestamp": datetime.now().isoformat(),
                    "session_id": session_id,
                    "query": query,
                    "state": state,
                    "conversation_history_length": len(session_data.conversation_history) if session_data.conversation_history else 0,
                    "memory": session_data.memory
                }
                
                # 将状态信息写入日志文件
                log_file_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "agent_execution_log.jsonl")
                try:
                    with open(log_file_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps(log_entry, ensure_ascii=False, default=str) + "\n")
                except Exception as log_error:
                    print(f"Failed to write to log file: {log_error}")
            
            # 创建后台任务
            task = asyncio.create_task(run_agent())
            
            # 用于跟踪已处理的步骤和工具调用
            processed_tool_calls = set()
            processed_tool_starts = set()  # 跟踪已发送的工具调用开始事件
            processed_reflections = set()
            processed_thoughts = set()  # 跟踪已发送的思考事件
            event_counter = 0
            thought_counter = 0
            reflection_counter = 0
            
            # 用于跟踪已处理的步骤和工具调用
            processed_tool_calls = set()
            processed_tool_starts = set()  # 跟踪已发送的工具调用开始事件
            processed_reflections = set()
            processed_thoughts = set()  # 跟踪已发送的思考事件
            event_counter = 0
            thought_counter = 0
            reflection_counter = 0
            
            # 处理队列中的事件
            while True:
                # 检查是否被中断
                if session_data.interrupted:
                    # 发送停止事件
                    data = {
                        "type": "stop",
                        "reason": "user_requested",
                        "elapsed_ms": int((time.perf_counter() - request_started_at) * 1000)
                    }
                    yield f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
                    break
                
                step = await event_queue.get()
                
                # 检查是否执行完成
                if step is None:
                    break
                
                # 处理思考步骤 - 只处理非空的思考内容，避免重复发送
                if step.get('thought') and step.get('thought').strip():
                    # 创建唯一的思考标识符，避免重复发送相同的思考内容
                    import hashlib
                    thought_hash = hashlib.md5(step['thought'].encode('utf-8')).hexdigest()
                    thought_key = f"thought-{step.get('iteration', 0)}-{thought_hash}"
                    if thought_key not in processed_thoughts:
                        # 生成唯一的 eventId，确保每一步都创建新的思考事件
                        event_id = f"thinking-{thought_counter}-{event_counter}"
                        event_counter += 1
                        thought_counter += 1
                        data = {
                            "type": "thinking",
                            "content": step['thought'],
                            "event_id": event_id,
                            "display_type": "thinking",
                            "tool_data": {
                                "thought": step['thought'],
                                "display_type": "thinking"
                            }
                        }
                        yield f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
                        await asyncio.sleep(0.1)  # 减少延迟，提高响应速度
                        processed_thoughts.add(thought_key)
                
                # 处理工具调用
                for tool_call in step.get('tool_calls', []):
                    tool_call_key = f"tool-{tool_call['id']}"
                    tool_name = tool_call['name']
                    tool_args = tool_call.get('args', {})
                    display_name = display_tool_name(tool_name)
                    
                    # 发送工具调用开始 - 只处理一次
                    tool_start_key = f"start-{tool_call['id']}"
                    if tool_start_key not in processed_tool_starts:
                        data = {
                            "type": "tool_call",
                            "tool_name": display_name,
                            "arguments": tool_args,
                            "tool_call_id": tool_call['id']
                        }
                        yield f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
                        await asyncio.sleep(0.2)  # 增加延迟，确保顺序正确
                        processed_tool_starts.add(tool_start_key)
                    
                    # 发送工具结果 - 只有当结果存在时
                    if tool_call['result'].get('output') or tool_call['result'].get('error'):
                        # 根据工具类型设置不同的 display_type
                        display_type = "tool_result"
                        tool_data = {
                            "display_type": "tool_result",
                            "output": tool_call['result'].get('output', ''),
                            "args": tool_args
                        }
                        
                        # 为不同工具设置不同的 display_type
                        if tool_name == 'paper_search':
                            display_type = "search_results"
                            tool_data = {
                                "display_type": "search_results",
                                "results": [],
                                "count": 0,
                                "output": tool_call['result'].get('output', ''),
                                "args": tool_args
                            }
                        elif tool_name in ('author_search', 'batch_author_search'):
                            author_ids = tool_args.get('ids') or []
                            if isinstance(author_ids, str):
                                author_ids = [
                                    item.strip()
                                    for item in author_ids.replace(",", ";").split(";")
                                    if item.strip()
                                ]
                            author_count = len(author_ids) if author_ids else (1 if tool_args.get('id') else 0)
                            author_results = author_ids if author_ids else ([tool_args.get('id')] if tool_args.get('id') else [])
                            display_type = "search_results"
                            tool_data = {
                                "display_type": "search_results",
                                "results": author_results,
                                "count": author_count,
                                "output": tool_call['result'].get('output', ''),
                                "args": tool_args
                            }
                        
                        data = {
                            "type": "tool_result",
                            "tool_call_id": tool_call['id'],
                            "output": tool_call['result'].get('output', ''),
                            "display_type": display_type,
                            "tool_data": tool_data
                        }
                        yield f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
                        await asyncio.sleep(0.2)  # 增加延迟，确保顺序正确
                        
                        # 如果有反思内容，也发送反思事件 - 只发送一次
                        reflection_key = f"reflection-{tool_call['id']}"
                        if tool_call.get('reflection') and reflection_key not in processed_reflections:
                            reflection_event_id = f"reflection-{reflection_counter}-{event_counter}"
                            event_counter += 1
                            reflection_counter += 1
                            reflection_data = {
                                "type": "reflection",
                                "content": tool_call['reflection'],
                                "event_id": reflection_event_id,
                                "display_type": "reflection",
                                "tool_data": {
                                    "reflection": tool_call['reflection'],
                                    "display_type": "reflection"
                                }
                            }
                            yield f"data: {json.dumps(reflection_data, ensure_ascii=False)}\n\n"
                            await asyncio.sleep(0.1)  # 减少延迟，提高响应速度
                            processed_reflections.add(reflection_key)
                        
                        processed_tool_calls.add(tool_call_key)
            
            # 等待后台任务完成
            await task
            
            # 发送最终答案
            if state and state.get('final_answer') and not session_data.interrupted:
                final_elapsed_ms = elapsed_ms if elapsed_ms is not None else int((time.perf_counter() - request_started_at) * 1000)
                data = {
                    "type": "answer",
                    "content": state['final_answer'],
                    "elapsed_ms": final_elapsed_ms
                }
                yield f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
                await asyncio.sleep(0.1)
            
            # 发送完成信号
            if not session_data.interrupted:
                final_elapsed_ms = elapsed_ms if elapsed_ms is not None else int((time.perf_counter() - request_started_at) * 1000)
                data = {
                    "type": "complete",
                    "elapsed_ms": final_elapsed_ms
                }
                yield f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
        except Exception as e:
            elapsed_ms = int((time.perf_counter() - request_started_at) * 1000)
            data = {
                "type": "error",
                "message": str(e),
                "elapsed_ms": elapsed_ms
            }
            try:
                yield f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
            except BrokenPipeError:
                # 前端断开连接，停止发送
                return
            except Exception:
                # 其他错误，继续执行
                pass
        finally:
            # 重置中断状态
            session_data.interrupted = False
    
    return StreamingResponse(
        generate_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )

# 停止智能代理执行的路由
@app.post("/intelligent/stop")
async def stop_intelligent(session_id: str = Form(...), message_id: str = Form(...)):
    """停止智能代理的执行"""
    if session_id in sessions:
        session_data = sessions[session_id]
        session_data.interrupted = True
        return {"success": True, "message": "停止请求已发送"}
    else:
        return {"success": False, "message": "会话不存在"}

# 意见反馈路由
@app.post("/feedback")
async def submit_feedback(
    search_input: str = Form(...),
    search_feedback: str = Form(...),
    search_time: str = Form(...),
    submitter_name: str = Form(None),
    contact_info: str = Form(None)
):
    """保存意见反馈到Excel文件"""
    try:
        if not EXCEL_AVAILABLE:
            return JSONResponse(
                {"success": False, "message": "openpyxl库未安装，无法保存反馈"},
                status_code=500
            )
        
        # 获取项目根目录（academic-recommendation-system）
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        excel_file_path = os.path.join(project_root, "意见反馈.xlsx")
        
        # 获取当前时间
        submit_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        # 检查文件是否存在
        if os.path.exists(excel_file_path):
            # 打开现有文件
            wb = openpyxl.load_workbook(excel_file_path)
            ws = wb.active
        else:
            # 创建新文件
            wb = Workbook()
            ws = wb.active
            ws.title = "意见反馈"
            # 添加表头
            headers = ["提交时间", "检索的输入", "检索的反馈", "检索大致的时间", "提交人姓名", "联系方式（邮箱或微信）"]
            ws.append(headers)
            # 设置表头样式
            header_font = Font(bold=True)
            header_fill = PatternFill(start_color="CCE5FF", end_color="CCE5FF", fill_type="solid")
            for cell in ws[1]:
                cell.font = header_font
                cell.fill = header_fill
                cell.alignment = Alignment(horizontal="center", vertical="center")
        
        # 添加新数据
        ws.append([submit_time, search_input, search_feedback, search_time, submitter_name, contact_info])
        
        # 保存文件
        wb.save(excel_file_path)
        wb.close()
        
        return {"success": True, "message": "反馈已保存"}
        
    except Exception as e:
        return JSONResponse(
            {"success": False, "message": f"保存反馈失败: {str(e)}"},
            status_code=500
        )

@app.get("/intelligent/session/messages/{session_id}")
async def get_session_messages(session_id: str):
    """获取会话的完整消息历史"""
    import time
    import json
    import os
    
    # 尝试从文件加载会话历史
    session_file_path = os.path.join("storage", "sessions", f"{session_id}.json")
    if os.path.exists(session_file_path):
        try:
            with open(session_file_path, 'r', encoding='utf-8') as f:
                session_data = json.load(f)
                
                # 处理从文件加载的对话历史（支持新旧两种格式）
                messages = []
                history = session_data.get("messages", session_data.get("conversation_history", []))
                for i, msg in enumerate(history):
                    message_obj = {
                        "id": f"msg_{session_id}_{i}_{int(time.time())}",
                        "role": msg["role"],
                        "content": msg.get("content", ""),  # 可能没有 content 字段
                        "timestamp": int(time.time() * 1000)  # 当前时间戳
                    }
                    # 如果是助手消息，需要构建完整的 HTML 格式，包含思考、工具调用等
                    if msg["role"] == "assistant":
                        # 支持新旧两种格式，统一转换为前端可以渲染的数据结构
                        steps_data = []
                        
                        if "steps" in msg:
                            # 新格式：steps 是扁平化的数组，每个元素有 type 字段
                            for step in msg.get("steps", []):
                                step_info = {
                                    "type": step.get("type"),
                                    "iteration": step.get("iteration", 0),
                                    "timestamp": step.get("timestamp")
                                }
                                
                                # 根据 type 处理不同类型的步骤
                                if step.get("type") == "thought":
                                    step_info["content"] = step.get("content", "")
                                elif step.get("type") == "tool_call":
                                    step_info["name"] = display_tool_name(step.get("name", "Unknown"))
                                    step_info["args"] = step.get("args", {})
                                    step_info["result"] = step.get("result", "")
                                elif step.get("type") == "reflection":
                                    step_info["content"] = step.get("content", "")
                                
                                steps_data.append(step_info)
                            
                            # 构建包含步骤数据的 HTML，前端会解析并渲染
                            content_html = build_assistant_response_with_steps(
                                msg.get("content", ""),
                                steps_data,
                                elapsed_ms=msg.get("elapsed_ms")
                            )
                        elif isinstance(msg.get("full_response"), dict):
                            # 旧格式：使用 full_response 字段
                            content_html = build_assistant_response_html(msg["full_response"])
                        else:
                            # 简单的文本响应
                            content_html = build_answer_event_html(msg.get("content", ""), elapsed_ms=msg.get("elapsed_ms"))
                        message_obj["content"] = content_html
                    messages.append(message_obj)
                return {"messages": messages, "sessionId": session_id}
        except Exception as e:
            print(f"Error loading session from file: {e}")
            import traceback
            traceback.print_exc()
    
    # 如果文件不存在或加载失败，回退到内存中的历史
    if session_id in sessions:
        session_data = sessions[session_id]
        # 将后端的对话历史转换为前端需要的格式
        messages = []
        for i, msg in enumerate(session_data.conversation_history):
            message_obj = {
                "id": f"msg_{session_id}_{i}_{int(time.time())}",
                "role": msg["role"],
                "content": msg.get("content", ""),  # 可能没有 content 字段
                "timestamp": int(time.time() * 1000)  # 当前时间戳
            }
            # 如果是助手消息，需要构建完整的 HTML 格式，包含思考、工具调用等
            if msg["role"] == "assistant":
                # 支持新旧两种格式
                if "steps" in msg:
                    # 新格式
                    # 如果没有 content 字段，从 steps 中提取 final_answer
                    final_answer = msg.get("content", "")
                    if not final_answer and msg.get("steps"):
                        # 尝试从最后一个步骤中获取
                        last_step = msg["steps"][-1]
                        if last_step.get("reflection"):
                            final_answer = last_step["reflection"]
                    
                    response_data = {
                        "thinking_steps": [],
                        "tool_calls": [],
                        "reflections": [],
                        "final_answer": final_answer,
                        "elapsed_ms": msg.get("elapsed_ms")
                    }
                    
                    for step in msg.get("steps", []):
                        if step.get("thought"):
                            response_data["thinking_steps"].append({
                                "content": step["thought"],
                                "iteration": step.get("iteration", 0),
                                "timestamp": step.get("timestamp")
                            })
                        
                        if step.get("tool_calls"):
                            for tc in step["tool_calls"]:
                                response_data["tool_calls"].append({
                                    "name": display_tool_name(tc.get("name", "Unknown")),
                                    "arguments": tc.get("args", {}),
                                    "result": tc.get("result", ""),
                                    "timestamp": step.get("timestamp")
                                })
                        
                        if step.get("reflection"):
                            response_data["reflections"].append({
                                "content": step["reflection"],
                                "timestamp": step.get("timestamp")
                            })
                    
                    content_html = build_assistant_response_html(response_data)
                elif isinstance(msg.get("full_response"), dict):
                    # 旧格式
                    content_html = build_assistant_response_html(msg["full_response"])
                else:
                    # 简单的文本响应
                    content_html = build_answer_event_html(msg.get("content", ""), elapsed_ms=msg.get("elapsed_ms"))
                message_obj["content"] = content_html
            messages.append(message_obj)
        return {"messages": messages, "sessionId": session_id}
    else:
        return {"messages": [], "sessionId": session_id}


def format_elapsed_label(elapsed_ms):
    """Format elapsed milliseconds for server-rendered historical answers."""
    try:
        total_seconds = max(0, float(elapsed_ms) / 1000)
    except (TypeError, ValueError):
        return None

    if total_seconds < 60:
        return f"{total_seconds:.1f} 秒" if total_seconds < 10 else f"{round(total_seconds)} 秒"

    minutes = int(total_seconds // 60)
    seconds = round(total_seconds % 60)
    return f"{minutes} 分 {seconds} 秒"


def build_answer_event_html(final_answer, elapsed_ms=None):
    """Build the final-answer block with reusable actions."""
    elapsed_label = format_elapsed_label(elapsed_ms)
    runtime_html = ""
    if elapsed_label:
        runtime_html = f'''
            <div class="event-item runtime-event">
                <div class="answer-runtime completed">
                    <span class="runtime-dot"></span>
                    <span class="runtime-text">已完成 · 用时 {elapsed_label}</span>
                </div>
            </div>
        '''

    return f'''
        {runtime_html}
        <div class="answer-event">
            <div class="answer-content">
                {convert_markdown_to_html(final_answer)}
            </div>
            <textarea class="answer-markdown-source" hidden readonly>{escape_html(final_answer)}</textarea>
            <div class="answer-toolbar" aria-label="答案操作">
                <button type="button" class="toolbar-button" data-answer-action="copy" title="复制答案">
                    <svg viewBox="0 0 20 20" fill="none" xmlns="http://www.w3.org/2000/svg"><rect x="7" y="6" width="9" height="11" rx="2" stroke="currentColor" stroke-width="1.5"/><path d="M4 13V5C4 3.89543 4.89543 3 6 3H12" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/></svg>
                    <span>复制</span>
                </button>
                <button type="button" class="toolbar-button" data-answer-action="save" title="保存为 Markdown">
                    <svg viewBox="0 0 20 20" fill="none" xmlns="http://www.w3.org/2000/svg"><path d="M10 3V12M10 12L6.5 8.5M10 12L13.5 8.5" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/><path d="M4 15.5H16" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/></svg>
                    <span>保存为 Markdown</span>
                </button>
            </div>
        </div>
    '''


def build_assistant_response_html(response_data):
    """构建助手响应的完整HTML，包含思考、工具调用、反思等"""
    html_parts = ['<div class="agent-stream-display">', '<div class="streaming-steps-container">']
    
    # 添加思考步骤
    thinking_steps = response_data.get("thinking_steps", [])
    if thinking_steps:
        for step in thinking_steps:
            content = step.get("content", "") if isinstance(step, dict) else str(step)
            summary = content[:50] if len(content) > 50 else content
            html_parts.append(f'''
                <div class="event-item">
                    <div class="tool-event">
                        <div class="action-card action-pending">
                            <div class="action-header">
                                <div class="action-title">
                                    <svg class="action-title-icon" viewBox="0 0 20 20" fill="none" xmlns="http://www.w3.org/2000/svg"><path d="M10 17.5C14.1421 17.5 17.5 14.1421 17.5 10C17.5 5.85786 14.1421 2.5 10 2.5C5.85786 2.5 2.5 5.85786 2.5 10C2.5 14.1421 5.85786 17.5 10 17.5Z" stroke="#3b82f6" stroke-width="1.5"/><path d="M10 13C11.6569 13 13 11.6569 13 10C13 8.34315 11.6569 7 10 7C8.34315 7 7 8.34315 7 10C7 11.6569 8.34315 13 10 13Z" stroke="#3b82f6" stroke-width="1.5"/><path d="M10 5V5.01" stroke="#3b82f6" stroke-width="1.5" stroke-linecap="round"/></svg>
                                    <span class="action-name">思考</span>
                                    <span class="action-summary">{escape_html(summary)}...</span>
                                </div>
                                <div class="action-show-icon">▼</div>
                            </div>
                            <div class="action-details" style="display: block;">
                                <div class="thinking-detail-content">{escape_html(content)}</div>
                            </div>
                        </div>
                    </div>
                </div>
            ''')
    
    # 添加工具调用步骤
    tool_calls = response_data.get("tool_calls", [])
    if tool_calls:
        for tool_call in tool_calls:
            name = tool_call.get("name", "工具调用") if isinstance(tool_call, dict) else "工具调用"
            if isinstance(tool_call, dict):
                name = display_tool_name(name)
            arguments = tool_call.get("arguments", {}) if isinstance(tool_call, dict) else {}
            result = tool_call.get("result", "") if isinstance(tool_call, dict) else str(tool_call)
            args_str = str(arguments)
            args_summary = args_str[:50] if len(args_str) > 50 else args_str
            
            html_parts.append(f'''
                <div class="event-item">
                    <div class="tool-event">
                        <div class="action-card action-executing">
                            <div class="action-header">
                                <div class="action-title">
                                    <svg class="action-title-icon" viewBox="0 0 20 20" fill="none" xmlns="http://www.w3.org/2000/svg"><path d="M12.5 7.5L11.871 5.20204C11.7647 4.81683 11.4718 4.52388 11.0866 4.41759C10.7014 4.3113 10.2832 4.40095 10.0001 4.65837L7.50006 6.87503L5.00006 4.65837C4.71694 4.40095 4.29878 4.3113 3.91357 4.41759C3.52836 4.52388 3.23541 4.81683 3.12912 5.20204L2.50006 7.5L4.65831 10L2.50006 12.5L3.12912 14.798C3.23541 15.1832 3.52836 15.4761 3.91357 15.5824C4.29878 15.6887 4.71694 15.5991 5.00006 15.3416L7.50006 13.125L10.0001 15.3416C10.2832 15.5991 10.7014 15.6887 11.0866 15.5824C11.4718 15.4761 11.7647 15.1832 11.871 14.798L12.5 12.5L10.3417 10L12.5 7.5Z" stroke="#10b981" stroke-width="1.5"/><path d="M15.5 2.5L17.5 4.5M17.5 4.5L15.5 6.5M17.5 4.5H13" stroke="#10b981" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></svg>
                                    <span class="action-name">{name}</span>
                                    <span class="action-summary">{escape_html(args_summary)}...</span>
                                </div>
                                <div class="action-show-icon">▼</div>
                            </div>
                            <div class="action-details" style="display: block;">
                                <div class="tool-call-arguments">
                                    <strong>参数:</strong> {escape_html(args_str)}
                                </div>
                                <div class="tool-call-result">
                                    <strong>结果:</strong> {escape_html(result)}
                                </div>
                            </div>
                        </div>
                    </div>
                </div>
            ''')
    
    # 添加反思步骤
    reflections = response_data.get("reflections", [])
    if reflections:
        for reflection in reflections:
            content = reflection.get("content", "") if isinstance(reflection, dict) else str(reflection)
            summary = content[:50] if len(content) > 50 else content
            html_parts.append(f'''
                <div class="event-item">
                    <div class="tool-event">
                        <div class="action-card reflection">
                            <div class="action-header">
                                <div class="action-title">
                                    <svg class="action-title-icon" viewBox="0 0 20 20" fill="none" xmlns="http://www.w3.org/2000/svg"><path d="M10 17.5C14.1421 17.5 17.5 14.1421 17.5 10C17.5 5.85786 14.1421 2.5 10 2.5C5.85786 2.5 2.5 5.85786 2.5 10C2.5 14.1421 5.85786 17.5 10 17.5Z" stroke="#f59e0b" stroke-width="1.5"/><path d="M10 13C11.6569 13 13 11.6569 13 10C13 8.34315 11.6569 7 10 7C8.34315 7 7 8.34315 7 10C7 11.6569 8.34315 13 10 13Z" stroke="#f59e0b" stroke-width="1.5"/><path d="M10 5V5.01" stroke="#f59e0b" stroke-width="1.5" stroke-linecap="round"/></svg>
                                    <span class="action-name">反思</span>
                                    <span class="action-summary">{escape_html(summary)}...</span>
                                </div>
                                <div class="action-show-icon">▼</div>
                            </div>
                            <div class="action-details" style="display: block;">
                                <div class="thinking-detail-content">{escape_html(content)}</div>
                            </div>
                        </div>
                    </div>
                </div>
            ''')
    
    # 添加最终答案
    final_answer = response_data.get("final_answer", "")
    if final_answer:
        html_parts.append(build_answer_event_html(final_answer, elapsed_ms=response_data.get("elapsed_ms")))
    
    html_parts.append('</div>')
    html_parts.append('</div>')
    
    return "".join(html_parts)


def build_assistant_response_with_steps(final_answer, steps_data, elapsed_ms=None):
    """构建助手响应的 HTML，包含步骤数据供前端渲染"""
    # 将步骤数据编码为 JSON，嵌入到 HTML 中
    # 前端会解析这个 JSON 并使用 addThinkingStep、addToolStep 等函数渲染
    import json
    
    html_parts = ['<div class="agent-stream-display">', '<div class="streaming-steps-container">']
    
    # 添加步骤数据的 JSON，前端会解析并渲染
    # 将最终回答作为最后一个步骤添加到 steps_data 中
    if steps_data:
        # 如果有最终回答，添加到步骤数组的末尾
        if final_answer:
            steps_data.append({
                "type": "final_answer",
                "content": final_answer,
                "elapsed_ms": elapsed_ms
            })
        
        steps_json = json.dumps(steps_data, ensure_ascii=False)
        html_parts.append(f'<script type="application/json" class="steps-data">{steps_json}</script>')
    elif final_answer:
        # 如果没有步骤但有最终回答，创建一个只包含最终回答的步骤数组
        steps_json = json.dumps([{
            "type": "final_answer",
            "content": final_answer,
            "elapsed_ms": elapsed_ms
        }], ensure_ascii=False)
        html_parts.append(f'<script type="application/json" class="steps-data">{steps_json}</script>')
    
    # 不再直接添加最终回答的 HTML，而是通过前端 JavaScript 渲染
    # 这样可以确保正确的显示顺序
    
    html_parts.append('</div>')
    html_parts.append('</div>')
    
    return "".join(html_parts)


def escape_html(text):
    """转义HTML特殊字符"""
    if not isinstance(text, str):
        text = str(text)
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;").replace("'", "&#x27;")


def convert_markdown_to_html(md_text):
    """将Markdown转换为HTML"""
    import re

    if not isinstance(md_text, str):
        md_text = str(md_text)

    def sanitize_href(href):
        value = str(href or "").strip()
        if re.match(r'^(https?://|mailto:|/|#)', value, flags=re.IGNORECASE):
            return escape_html(value)
        return "#"

    def format_inline(text):
        tokens = []
        value = str(text)

        def push_token(html):
            token = f"@@MD_TOKEN_{len(tokens)}@@"
            tokens.append(html)
            return token

        value = re.sub(
            r'`([^`]+)`',
            lambda match: push_token(f"<code>{escape_html(match.group(1))}</code>"),
            value,
        )
        value = re.sub(
            r'\[([^\]]+)\]\(([^)\s]+)\)',
            lambda match: push_token(
                f'<a href="{sanitize_href(match.group(2))}" target="_blank" rel="noopener noreferrer">'
                f'{escape_html(match.group(1))}</a>'
            ),
            value,
        )

        html = escape_html(value)
        html = re.sub(r'\*\*([^*\n]+)\*\*', r'<strong>\1</strong>', html)
        html = re.sub(r'__([^_\n]+)__', r'<strong>\1</strong>', html)
        html = re.sub(r'(^|[^*])\*([^*\n]+)\*(?!\*)', r'\1<em>\2</em>', html)
        html = re.sub(r'(^|[^_])_([^_\n]+)_(?!_)', r'\1<em>\2</em>', html)

        for index, token_html in enumerate(tokens):
            html = html.replace(f"@@MD_TOKEN_{index}@@", token_html)
        return html

    def split_table_row(row):
        trimmed = str(row or "").strip()
        if trimmed.startswith("|"):
            trimmed = trimmed[1:]
        if trimmed.endswith("|"):
            trimmed = trimmed[:-1]
        return [cell.strip() for cell in trimmed.split("|")]

    def is_table_row(line):
        trimmed = str(line or "").strip()
        return "|" in trimmed and len(split_table_row(trimmed)) >= 2

    def is_table_separator(line):
        trimmed = str(line or "").strip()
        if "|" not in trimmed:
            return False
        cells = split_table_row(trimmed)
        return len(cells) >= 2 and all(re.match(r'^:?-{3,}:?$', cell.strip()) for cell in cells)

    def is_table_start(lines, index):
        return index + 1 < len(lines) and is_table_row(lines[index]) and is_table_separator(lines[index + 1])

    def build_table(rows):
        headers = "".join(f"<th>{format_inline(cell)}</th>" for cell in rows[0])
        body_rows = []
        for row in rows[1:]:
            cells = "".join(f"<td>{format_inline(cell)}</td>" for cell in row)
            body_rows.append(f"<tr>{cells}</tr>")
        return f'<table class="markdown-table"><thead><tr>{headers}</tr></thead><tbody>{"".join(body_rows)}</tbody></table>'

    def is_block_start(lines, index):
        line = lines[index] if index < len(lines) else ""
        trimmed = line.strip()
        return (
            not trimmed
            or trimmed.startswith("```")
            or re.match(r'^(#{1,6})\s+', trimmed)
            or re.match(r'^([-*_]\s*){3,}$', trimmed)
            or re.match(r'^>\s?', trimmed)
            or re.match(r'^\s*[-*+]\s+', line)
            or re.match(r'^\s*\d+[.)]\s+', line)
            or is_table_start(lines, index)
        )

    def parse_list(lines, start_index):
        ordered = bool(re.match(r'^\s*\d+[.)]\s+', lines[start_index]))
        matcher = re.compile(r'^\s*\d+[.)]\s+(.+)$' if ordered else r'^\s*[-*+]\s+(.+)$')
        tag = "ol" if ordered else "ul"
        items = []
        index = start_index

        while index < len(lines):
            match = matcher.match(lines[index])
            if not match:
                break
            item_text = match.group(1).strip()
            task_match = re.match(r'^\[([ xX])\]\s+(.+)$', item_text)
            if task_match:
                checked = " checked" if task_match.group(1).lower() == "x" else ""
                item_html = f'<input type="checkbox" disabled{checked}> {format_inline(task_match.group(2))}'
            else:
                item_html = format_inline(item_text)
            items.append(f"<li>{item_html}</li>")
            index += 1

        return f"<{tag}>{''.join(items)}</{tag}>", index

    lines = md_text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    blocks = []
    index = 0

    while index < len(lines):
        line = lines[index]
        trimmed = line.strip()

        if not trimmed:
            index += 1
            continue

        if trimmed.startswith("```"):
            code_lines = []
            index += 1
            while index < len(lines) and not lines[index].strip().startswith("```"):
                code_lines.append(lines[index])
                index += 1
            if index < len(lines):
                index += 1
            code_text = "\n".join(code_lines)
            blocks.append(f"<pre><code>{escape_html(code_text)}</code></pre>")
            continue

        if is_table_start(lines, index):
            rows = [split_table_row(lines[index])]
            index += 2
            while index < len(lines) and is_table_row(lines[index]):
                rows.append(split_table_row(lines[index]))
                index += 1
            blocks.append(build_table(rows))
            continue

        heading_match = re.match(r'^(#{1,6})\s+(.+)$', trimmed)
        if heading_match:
            level = len(heading_match.group(1))
            blocks.append(f"<h{level}>{format_inline(heading_match.group(2))}</h{level}>")
            index += 1
            continue

        if re.match(r'^([-*_]\s*){3,}$', trimmed):
            blocks.append("<hr>")
            index += 1
            continue

        if re.match(r'^>\s?', trimmed):
            quote_lines = []
            while index < len(lines) and re.match(r'^>\s?', lines[index].strip()):
                quote_lines.append(re.sub(r'^>\s?', '', lines[index].strip()))
                index += 1
            blocks.append(f"<blockquote>{'<br>'.join(format_inline(item) for item in quote_lines)}</blockquote>")
            continue

        if re.match(r'^\s*[-*+]\s+', line) or re.match(r'^\s*\d+[.)]\s+', line):
            html, index = parse_list(lines, index)
            blocks.append(html)
            continue

        paragraph_lines = []
        while index < len(lines) and not is_block_start(lines, index):
            paragraph_lines.append(lines[index].strip())
            index += 1
        if paragraph_lines:
            blocks.append(f"<p>{'<br>'.join(format_inline(item) for item in paragraph_lines)}</p>")

    return "\n".join(blocks)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "web_app:app",
        host="0.0.0.0",
        port=16787,
        reload=True
    )
