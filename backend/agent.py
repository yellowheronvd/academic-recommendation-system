from typing import TypedDict, List, Optional, Literal , Annotated
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain.chat_models import init_chat_model
from langgraph.graph.message import add_messages
import os
from langgraph.graph import StateGraph, END
from langgraph.types import interrupt, Command
from langsmith import traceable
from langgraph.checkpoint.memory import MemorySaver
from dotenv import load_dotenv
load_dotenv() 

# 导入外部模块
from academic_paper_search import paper_search
from academic_author_search_by_name import search_author_by_name
from academic_author_search import author_search
from author_rerank import author_rerank
from intent_detect import intent_detect

os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_API_KEY"] = os.getenv("langchain_API_KEY")

class ConversationState(TypedDict):
    """对话相关状态。"""
    messages: Annotated[list, add_messages]
    original_query: Optional[str]  # 原始查询
    query_expansion: Optional[str]  # 查询扩展结果
    progress: Optional[dict]  # 进度追踪信息：{"step": str, "status": str, "message": str, "data": dict}
                                    
class RouteState(TypedDict):
    """路由相关状态。"""
    route_decision: Optional[str]  # 路由决策结果：'field_search', 'name_search', 'id_search','dialogue'

class SearchState(TypedDict):
    """搜索相关状态。"""
    author_details: List[dict]  # 作者详细信息列表（包含论文信息）
    candidates: List[dict]  # 候选作者列表（用于重名情况）
    need_selection: bool  # 是否需要用户选择

class AuthorState(TypedDict):
    """作者标识相关状态。"""
    name: Optional[str]  # 从路由节点提取的作者姓名
    id: Optional[str]  # 从路由节点提取的作者学工号

class BaseState(TypedDict):
    """定义智能体工作流的状态。"""
    conversation: ConversationState  # 对话相关状态
    route: RouteState  # 路由相关状态
    search: SearchState  # 搜索相关状态
    author: AuthorState  # 作者标识相关状态

# 初始化语言模型
def initialize_llms():
    global llm1, llm2, llm3
    llm1 = init_chat_model(
        "qwen-plus",
        model_provider="openai",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        api_key= os.getenv("agent_API_KEY"),
        temperature=0.0
    )

    llm2 = init_chat_model(
        "qwen-flash",
        model_provider="openai",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        api_key= os.getenv("agent_API_KEY"),
        temperature=0.0
    )

    llm3 = init_chat_model(
        "qwen-max",
        model_provider="openai",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        api_key= os.getenv("result_explanation_API_KEY"),
        temperature=0.0
    )

# 确保语言模型已初始化
def ensure_llms_initialized():
    global llm1, llm2, llm3
    if 'llm1' not in globals() or llm1 is None or llm2 is None or llm3 is None:
        initialize_llms()

# 初始初始化
llm1 = None
llm2 = None
llm3 = None
initialize_llms()

@traceable(run_type="llm", name="Route Node")
def route_node(state: BaseState) -> BaseState:
    """路由节点：根据用户输入确定后续操作。"""
    ensure_llms_initialized()
    messages = state["conversation"]["messages"]
    last_user_message = messages[-1].content
    state["conversation"]["progress"] = {
        "step": "route_node",
        "status": "processing",
        "message": "正在分析用户意图...",
        "data": {"query": last_user_message}
    }
    decision, params = intent_detect(last_user_message)
    #验证decision是否为field_search, name_search, ID_search, dialogue
    if decision not in ['field_search', 'name_search', 'ID_search']:
        decision = 'dialogue'
    state["route"]["route_decision"] = decision
    if decision == 'name_search':
        state["author"]["name"] = params.get('name') if isinstance(params, dict) else params
    elif decision == 'ID_search':
        state["author"]["id"] = params.get('ID') if isinstance(params, dict) else params
    return state

@traceable(run_type="tool", name="Field Search Node")
def field_search_node(state: BaseState) -> Command[Literal["generate_response_node"]]:
    """领域搜索节点：根据用户输入的研究领域进行搜索。"""
    ensure_llms_initialized()
    query = state["conversation"]["messages"][-1].content
    state["conversation"]["progress"] = {
        "step": "field_search_node",
        "status": "processing",
        "message": f"正在搜索研究领域 '{query}' 的相关学者...",
        "data": {"query": query}
    }
    query_expanded,search_results = paper_search(query=query, top_k=80, test_mode=False)
    author_details = author_rerank(paper_results=search_results, original_query=query)
    state["conversation"]["query_expansion"] = query_expanded
    state["conversation"]["original_query"] = query
    state["search"]["author_details"] = author_details
    return Command(goto="generate_response_node", update=state) 

@traceable(run_type="tool", name="Name Search Node")
def name_search_node(state: BaseState) -> Command[Literal["route_node", "generate_response_node"]]:
    """姓名搜索节点：根据用户输入的作者姓名进行搜索。"""
    ensure_llms_initialized()
    name = state["author"]["name"]
    state["conversation"]["progress"] = {
        "step": "name_search_node",
        "status": "processing",
        "message": f"正在搜索姓名包含 '{name}' 的学者...",
        "data": {"name": name}
    }
    search_result = search_author_by_name(author_name=name, top_k=50, test_mode=False)
    if search_result["results"] == [] and search_result["candidates"] == []:
        # 情况2：没有结果，发送 AIMessage 说明查找失败，然后 Interrupt 等待用户新输入
        state["conversation"]["messages"].append(AIMessage(content=f"未找到姓名包含 '{name}' 的学者，请重新检索。"))
        state["search"]["need_selection"] = False
        state["search"]["candidates"] = []
        state["search"]["author_details"] = []
        # Interrupt 等待用户新输入，返回值即为用户的回复
        user_input = interrupt({"type": "search_failed"})
        # 用户输入后，将输入作为新的 HumanMessage 添加到消息历史
        state["conversation"]["messages"].append(HumanMessage(content=user_input))
        # 回到 route_node 处理新输入
        return Command(goto="route_node", update=state)
    elif search_result["need_selection"] == True:
        # 情况3：重名作者，构建候选列表作为 AIMessage 返回，并 Interrupt 等待用户回复
        candidates = search_result["candidates"]
        # 返回的候选列表应该要换行，每个候选之间用空行隔开
        candidate_list = "\n\n".join([
            f"{c['index']}. 姓名: {c['name']}, 部门: {c['department']}, 论文数量: {c['paper_count']}, 学者ID: {c['scholar_id']} "
            for c in candidates
        ])
        message = f"找到 {len(candidates)} 个名称包含 '{name}' 的学者，请选择想要查询的学者学工号：\n{candidate_list}"
        state["conversation"]["messages"].append(AIMessage(content=message))
        state["search"]["need_selection"] = True
        state["search"]["candidates"] = candidates
        # Interrupt 等待用户回复
        user_selection = interrupt({"type": "author_selection"})
        # 用户回复后，将选择的内容作为新的用户消息添加到消息历史
        state["conversation"]["messages"].append(HumanMessage(content=str(user_selection)))
        # 回到 route_node 重新处理用户的选择
        return Command(goto="route_node", update=state)
    else:
        # 情况1：只有一个作者结果，将结果放入 author_details，然后转到 generate_response_node
        state["search"]["author_details"] = search_result["results"]
        state["search"]["need_selection"] = False
        state["search"]["candidates"] = []
        return Command(goto="generate_response_node", update=state)

@traceable(run_type="tool", name="ID Search Node")
def id_search_node(state: BaseState) -> Command[Literal["route_node", "generate_response_node"]]:
    """ID搜索节点：根据用户输入的作者ID进行搜索。"""
    ensure_llms_initialized()
    id = state["author"]["id"]
    state["conversation"]["progress"] = {
        "step": "id_search_node",
        "status": "processing",
        "message": f"正在搜索学工号为 '{id}' 的学者...",
        "data": {"id": id}
    }
    # 调用 author_search 函数获取搜索结果
    search_result = author_search(scholar_id=id, top_k=50, test_mode=False)
    if search_result == []:
        # 情况1：没有结果，发送 AIMessage 说明查找失败，然后 Interrupt 等待用户新输入
        state["conversation"]["messages"].append(AIMessage(content=f"未找到学工号为 '{id}' 的学者，请确认学工号是否正确，或尝试其他搜索方式。"))
        # Interrupt 等待用户新输入
        user_input = interrupt({"type": "search_failed"})
        # 用户输入后，将输入作为新的 HumanMessage 添加到消息历史
        state["conversation"]["messages"].append(HumanMessage(content=user_input))
        # 回到 route_node 处理新输入
        return Command(goto="route_node", update=state)
    else:
        # 情况2：找到结果，然后转到 generate_response_node
        state["search"]["author_details"] = search_result
        return Command(goto="generate_response_node", update=state)
        
@traceable(run_type="tool", name="Dialogue Node")
def dialogue_node(state: BaseState) -> Command[Literal["route_node"]]:
    """对话节点：处理用户的一般对话请求。"""
    ensure_llms_initialized()
    messages = state["conversation"]["messages"]
    latest_message = messages[-1]
    if isinstance(latest_message, HumanMessage):
        state["conversation"]["progress"] = {
            "step": "dialogue_node",
            "status": "processing",
            "message": "正在生成澄清问题...",
            "data": {"user_input": latest_message.content}
        }
        # 系统提示词：用于生成澄清问题
        dialogue_system = SystemMessage(content="""你是一个学术推荐系统的智能助手，你的任务是回答用户的一般对话请求，包括但不限于：

            1. 询问推荐系统的功能
            2. 询问推荐系统的使用方法
            3. 其他一般性问题

            系统的主要功能：
            - 智能论文检索：基于研究方向关键词语义拓展后进行搜索
            - 学者精准推荐：根据研究领域、学者ID或姓名进行匹配
            - 多维度排序：综合考虑时效性、相关性和论文数量对学者结果进行智能排序
            - 对话式交互：支持多轮对话和上下文理解，提供连续的搜索体验
            - 实时进度反馈：流式返回搜索结果，实时显示搜索进度和耗时
            - 论文详情展示：展示每篇论文的标题、作者、发表时间、关键词、期刊/会议等信息

            具体检索方式：
            - 领域检索：输入研究领域关键词，系统会进行语义搜索、向量表示和精排，综合考虑论文时效性、相关性和学者数量，返回最相关的学者列表
            - 姓名检索：支持模糊匹配，处理重名情况，返回所有匹配的学者供选择
            - ID检索：通过学工号精确匹配，返回指定学者的详细信息及相关学者

            请用友好、专业的语气回答用户问题，并引导用户使用系统的搜索功能。""")

        # 将所有消息历史传递给 LLM，让它能够理解完整的对话上下文
        dialogue_response = llm2.invoke([dialogue_system] + messages)
        dialogue_question = dialogue_response.content.strip()
        state["conversation"]["messages"].append(AIMessage(content=dialogue_question))
        user_response = interrupt({"type": "dialogue"})
        state["conversation"]["messages"].append(HumanMessage(content=user_response))
        return Command[Literal['route_node']](goto="route_node", update=state)
    else:
        # 如果最新消息不是 HumanMessage，说明状态异常，返回错误信息
        state["conversation"]["messages"].append(AIMessage(content="系统错误：最新消息不是 HumanMessage 类型，无法处理。"))
        return Command(goto="generate_response_node", update=state)

@traceable(run_type="llm", name='Generate Response Node')
def generate_response_node(state: BaseState) -> Command[Literal["route_node"]]:
    """生成响应节点：根据用户输入和搜索结果生成最终的响应。"""
    ensure_llms_initialized()
    state["conversation"]["progress"] = {
        "step": "generate_response_node",
        "status": "processing",
        "message": "正在生成推荐响应...",
        "data": {"author_count": len(state["search"]["author_details"])}
    }
    # 获取作者详细信息
    author_details = state["search"]["author_details"][:10]  # 只取前10个
    # 将最近的几条消息提取出来
    recent_messages = state["conversation"]["messages"][-5:]
    # 获取最新的人类消息
    latest_message = state["conversation"]["messages"][-1]
    if not isinstance(latest_message, HumanMessage):
        # 如果最后一条不是人类消息，查找最近的人类消息
        for msg in reversed(state["conversation"]["messages"]):
            if isinstance(msg, HumanMessage):
                latest_message = msg
                break
    
    # 构建系统提示词
    system_prompt = SystemMessage(content=f"""你是一个专业的学术推荐助手，负责根据用户的输入和搜索结果生成最终的响应。请根据以下信息生成响应：
        1. 用户最近的对话历史：{recent_messages}
        2. 搜索到的前10条作者详细信息：{author_details}
        3. 用户的原始输入：{latest_message.content}
        如果用户输入的是领域相关，则总结并推荐最相关的学者作者，如果用户输入的是学工号或姓名，则返回的第一个作者是搜索的作者，其余作者为相关作者，总结第一个作者的研究方向和研究内容。
        返回结果不要使用latex格式，结果不要带*号，使用自然语言回答。
        """)
    # 调用 LLM 生成响应
    response = llm3.invoke([system_prompt, HumanMessage(content=latest_message.content)])
    state["conversation"]["messages"].append(AIMessage(content=response.content.strip()))
    # 等待用户输入
    user_response = interrupt({"type": "response"})
    state["conversation"]["messages"].append(HumanMessage(content=user_response))
    return Command(goto="route_node", update=state)
    
workflow = StateGraph(BaseState)
# 添加所有节点
workflow.add_node("route_node", route_node)
workflow.add_node("name_search_node", name_search_node)
workflow.add_node("id_search_node", id_search_node)
workflow.add_node("field_search_node", field_search_node)
workflow.add_node("clarification_node", clarification_node)
workflow.add_node("generate_response_node", generate_response_node)
# 设置入口点
workflow.set_entry_point("route_node")
# 从 route_node 到各个节点的条件边
workflow.add_conditional_edges(
    "route_node",
    lambda state: state["route"]["route_decision"],
    {
        "name_search": "name_search_node",
        "ID_search": "id_search_node", 
        "field_search": "field_search_node",
        "need_clarification": "clarification_node"
    }
)
# 添加从各搜索节点到生成响应节点的边
workflow.add_edge("name_search_node", "generate_response_node")
workflow.add_edge("id_search_node", "generate_response_node") 
workflow.add_edge("field_search_node", "generate_response_node")
workflow.add_edge("clarification_node", "route_node")
workflow.add_edge("generate_response_node", "route_node")

checkpointer = MemorySaver()
app = workflow.compile(checkpointer=checkpointer)

if __name__ == "__main__":
    # 设置线程ID，用于持久化状态
    thread_id = "user_123"
    # 设置用户初始输入
    user_input = "我想查询关于自然语言处理的学者"
    # 初始化状态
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
    # 运行应用
    for event in app.stream(initial_state, config={"configurable": {"thread_id": thread_id}}):
        if "__interrupt__" in result:
            # 获取中断信息
            interrupt_info = result["__interrupt__"]
            # 恢复执行，传入用户的回复
            result = app.invoke(Command(resume="用户的新输入"), config={"configurable": {"thread_id": "user_123"}})
        print(event)