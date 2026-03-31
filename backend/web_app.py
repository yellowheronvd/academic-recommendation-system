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
from intelligent_agent import create_agent_engine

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

# 会话存储，用于保存图实例和状态
sessions = {}

class SessionData:
    def __init__(self):
        self.state = None  # 用于存储状态
        self.interrupted = False
        self.thread_id = None  # 用于存储每个会话的thread ID
        self.current_node = None  # 用于存储当前节点
        self.conversation_history = []  # 用于存储对话历史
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
                            raw_authors = search_state.get("author_details", [])[:50]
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
                            raw_authors = search_state.get("author_details", [])[:50]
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
            # 创建智能代理引擎
            engine = create_agent_engine()
            
            # 创建一个队列来处理实时事件
            event_queue = asyncio.Queue()
            
            def callback(step):
                """同步回调函数，将步骤添加到队列"""
                # 检查是否被中断
                if session_data.interrupted:
                    return
                event_queue.put_nowait(step)
            
            # 启动智能代理执行（非阻塞）
            import threading
            state = None
            
            def run_agent():
                nonlocal state
                try:
                    # 使用会话中的对话历史作为上下文
                    llm_context = session_data.conversation_history
                    state = engine.execute(query, llm_context=llm_context, callback=callback)
                except Exception as e:
                    print(f"Agent execution error: {e}")
                    import traceback
                    traceback.print_exc()  # 打印完整错误堆栈
                finally:
                    # 执行完成后发送 None 作为结束信号
                    if not session_data.interrupted:
                        event_queue.put_nowait(None)
                        # 将本次对话添加到历史中
                        if state and state.get('final_answer'):
                            # 添加用户查询和AI回答到对话历史
                            session_data.conversation_history.append({"role": "user", "content": query})
                            session_data.conversation_history.append({"role": "assistant", "content": state['final_answer']})
                        
                        # 记录状态到日志文件，便于追踪问题
                        import json
                        import os
                        from datetime import datetime
                        
                        log_entry = {
                            "timestamp": datetime.now().isoformat(),
                            "session_id": session_id,
                            "query": query,
                            "state": state,
                            "conversation_history_length": len(session_data.conversation_history) if session_data.conversation_history else 0
                        }
                        
                        # 将状态信息写入日志文件
                        log_file_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "agent_execution_log.jsonl")
                        try:
                            with open(log_file_path, "a", encoding="utf-8") as f:
                                f.write(json.dumps(log_entry, ensure_ascii=False, default=str) + "\n")
                        except Exception as log_error:
                            print(f"Failed to write to log file: {log_error}")
            
            # 在后台线程中执行智能代理
            thread = threading.Thread(target=run_agent)
            thread.daemon = True
            thread.start()
            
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
                        "reason": "user_requested"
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
                    
                    # 发送工具调用开始 - 只处理一次
                    tool_start_key = f"start-{tool_call['id']}"
                    if tool_start_key not in processed_tool_starts:
                        data = {
                            "type": "tool_call",
                            "tool_name": tool_call['name'],
                            "arguments": tool_call['args'],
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
                            "args": tool_call['args']
                        }
                        
                        # 为不同工具设置不同的 display_type
                        if tool_call['name'] == 'paper_search':
                            display_type = "search_results"
                            tool_data = {
                                "display_type": "search_results",
                                "results": [],
                                "count": 0,
                                "output": tool_call['result'].get('output', ''),
                                "args": tool_call['args']
                            }
                        elif tool_call['name'] == 'author_search':
                            display_type = "search_results"
                            tool_data = {
                                "display_type": "search_results",
                                "results": [],
                                "count": 0,
                                "output": tool_call['result'].get('output', ''),
                                "args": tool_call['args']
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
            
            # 发送最终答案
            if state and state.get('final_answer') and not session_data.interrupted:
                data = {
                    "type": "answer",
                    "content": state['final_answer']
                }
                yield f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
                await asyncio.sleep(0.1)
            
            # 发送完成信号
            if not session_data.interrupted:
                data = {
                    "type": "complete"
                }
                yield f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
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

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "web_app:app",
        host="0.0.0.0",
        port=16787,
        reload=True
    )
