"""
流式接口示例代码
展示如何使用 LangGraph 的 stream 功能实时获取 Agent 进度
"""

from agent import app
from langchain_core.messages import HumanMessage
from langgraph.types import Command


def stream_agent_progress(user_input: str, thread_id: str = "user_123"):
    """
    流式获取 Agent 进度
    
    Args:
        user_input: 用户输入
        thread_id: 线程ID，用于持久化状态
        
    Returns:
        生成器，每次产生一个进度更新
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
    
    for event in app.stream(initial_state, config=config, stream_mode="updates"):
        for node_name, node_updates in event.items():
            if "conversation" in node_updates and "progress" in node_updates["conversation"]:
                progress = node_updates["conversation"]["progress"]
                yield {
                    "node": node_name,
                    "progress": progress
                }


def stream_agent_with_interrupt(user_input: str, thread_id: str = "user_123"):
    """
    流式获取 Agent 进度，并处理中断
    
    Args:
        user_input: 用户输入
        thread_id: 线程ID，用于持久化状态
        
    Returns:
        生成器，每次产生一个进度更新或中断信息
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
    
    for event in app.stream(initial_state, config=config, stream_mode="updates"):
        for node_name, node_updates in event.items():
            if "conversation" in node_updates and "progress" in node_updates["conversation"]:
                progress = node_updates["conversation"]["progress"]
                yield {
                    "type": "progress",
                    "node": node_name,
                    "progress": progress
                }
            
            if "__interrupt__" in node_updates:
                yield {
                    "type": "interrupt",
                    "node": node_name,
                    "interrupt": node_updates["__interrupt__"]
                }


def resume_agent(thread_id: str, user_input: str):
    """
    恢复中断的 Agent 执行
    
    Args:
        thread_id: 线程ID
        user_input: 用户输入（用于恢复中断）
        
    Returns:
        生成器，每次产生一个进度更新或中断信息
    """
    config = {"configurable": {"thread_id": thread_id}}
    
    for event in app.stream(Command(resume=user_input), config=config, stream_mode="updates"):
        for node_name, node_updates in event.items():
            if "conversation" in node_updates and "progress" in node_updates["conversation"]:
                progress = node_updates["conversation"]["progress"]
                yield {
                    "type": "progress",
                    "node": node_name,
                    "progress": progress
                }
            
            if "__interrupt__" in node_updates:
                yield {
                    "type": "interrupt",
                    "node": node_name,
                    "interrupt": node_updates["__interrupt__"]
                }


def stream_agent_full_state(user_input: str, thread_id: str = "user_123"):
    """
    流式获取 Agent 完整状态
    
    Args:
        user_input: 用户输入
        thread_id: 线程ID，用于持久化状态
        
    Returns:
        生成器，每次产生完整的图状态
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
    
    for state in app.stream(initial_state, config=config, stream_mode="values"):
        yield state


if __name__ == "__main__":
    print("=== 示例1：流式获取进度 ===")
    for update in stream_agent_progress("我想查询关于自然语言处理的学者"):
        print(f"节点: {update['node']}")
        print(f"进度: {update['progress']}")
        print("-" * 50)
    
    print("\n=== 示例2：流式获取完整状态 ===")
    for state in stream_agent_full_state("我想查询关于自然语言处理的学者"):
        if state["conversation"]["progress"]:
            print(f"当前进度: {state['conversation']['progress']}")
