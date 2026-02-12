"""
FastAPI 流式接口示例
展示如何通过 HTTP API 向前端提供实时进度更新
"""

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import json
import asyncio
from typing import Optional
from agent import app
from langchain_core.messages import HumanMessage
from langgraph.types import Command


app_api = FastAPI(title="学术推荐系统 API")


class UserInput(BaseModel):
    user_input: str
    thread_id: Optional[str] = "user_123"


class ResumeInput(BaseModel):
    thread_id: str
    user_input: str


async def progress_generator(user_input: str, thread_id: str):
    """
    生成 SSE 格式的进度更新
    """
    initial_state = {
        "conversation": {
            "messages": [HumanMessage(content=user_input)],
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
    
    config = {"configurable": {"thread_id": thread_id}}
    
    try:
        for event in app.stream(initial_state, config=config, stream_mode="updates"):
            for node_name, node_updates in event.items():
                if "conversation" in node_updates and "progress" in node_updates["conversation"]:
                    progress = node_updates["conversation"]["progress"]
                    data = {
                        "type": "progress",
                        "node": node_name,
                        "progress": progress
                    }
                    yield f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
                    await asyncio.sleep(0.1)
                
                if "__interrupt__" in node_updates:
                    data = {
                        "type": "interrupt",
                        "node": node_name,
                        "interrupt": node_updates["__interrupt__"]
                    }
                    yield f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
                    await asyncio.sleep(0.1)
    except Exception as e:
        data = {
            "type": "error",
            "message": str(e)
        }
        yield f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


async def resume_generator(thread_id: str, user_input: str):
    """
    生成 SSE 格式的恢复执行进度更新
    """
    config = {"configurable": {"thread_id": thread_id}}
    
    try:
        for event in app.stream(Command(resume=user_input), config=config, stream_mode="updates"):
            for node_name, node_updates in event.items():
                if "conversation" in node_updates and "progress" in node_updates["conversation"]:
                    progress = node_updates["conversation"]["progress"]
                    data = {
                        "type": "progress",
                        "node": node_name,
                        "progress": progress
                    }
                    yield f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
                    await asyncio.sleep(0.1)
                
                if "__interrupt__" in node_updates:
                    data = {
                        "type": "interrupt",
                        "node": node_name,
                        "interrupt": node_updates["__interrupt__"]
                    }
                    yield f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
                    await asyncio.sleep(0.1)
    except Exception as e:
        data = {
            "type": "error",
            "message": str(e)
        }
        yield f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


@app_api.post("/chat/stream")
async def chat_stream(input_data: UserInput):
    """
    流式聊天接口
    
    使用 Server-Sent Events (SSE) 实时推送进度更新
    """
    return StreamingResponse(
        progress_generator(input_data.user_input, input_data.thread_id),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )


@app_api.post("/chat/resume")
async def chat_resume(input_data: ResumeInput):
    """
    恢复中断的聊天
    
    使用 Server-Sent Events (SSE) 实时推送进度更新
    """
    return StreamingResponse(
        resume_generator(input_data.thread_id, input_data.user_input),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )


@app_api.get("/")
async def root():
    """API 根路径"""
    return {
        "message": "学术推荐系统 API",
        "endpoints": {
            "/chat/stream": "流式聊天接口 (POST)",
            "/chat/resume": "恢复中断的聊天 (POST)"
        }
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app_api, host="0.0.0.0", port=8000)
