from typing import TypedDict, List, Optional, Literal , Annotated
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain.chat_models import init_chat_model
from langgraph.graph.message import add_messages
import copy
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

FRONTEND_AUTHOR_LIMIT = 100
FRONTEND_TARGET_AUTHOR_PAPER_LIMIT = 100
FRONTEND_RELATED_AUTHOR_PAPER_LIMIT = 10
FIELD_SEARCH_FRONTEND_PAPER_TOP_K = 1000
FIELD_SEARCH_LLM_PAPER_TOP_K = 200
LLM_AUTHOR_TOP_K = 10
LLM_TARGET_AUTHOR_PAPER_LIMIT = 25

class ConversationState(TypedDict):
    """对话相关状态。"""
    messages: Annotated[list, add_messages]
    original_query: Optional[str]  # 原始查询
    query_expansion: Optional[str]  # 查询扩展结果
    progress: Optional[dict]  # 进度追踪信息：{"step": str, "status": str, "message": str, "data": dict}
                                    
class RouteState(TypedDict):
    """路由相关状态。"""
    route_decision: Optional[str]  # 路由决策结果：'field_search', 'name_search', 'id_search','need_clarification'

class SearchState(TypedDict):
    """搜索相关状态。"""
    author_details: List[dict]  # 作者详细信息列表（包含论文信息）
    llm_author_details: List[dict]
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
        "qwen3.5-flash",
        model_provider="openai",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        api_key= os.getenv("agent_API_KEY"),
        temperature=0.0
    )

    llm2 = init_chat_model(
        "qwen3.5-flash",
        model_provider="openai",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        api_key= os.getenv("agent_API_KEY"),
        temperature=0.0
    )

    llm3 = init_chat_model(
        "qwen3.5-flash",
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


def build_author_lookup_llm_details(author_details: List[dict]) -> List[dict]:
    """Keep author lookup context at the old size even when frontend data grows."""
    llm_details = copy.deepcopy((author_details or [])[:LLM_AUTHOR_TOP_K])

    for index, author in enumerate(llm_details):
        related_papers = author.get("related_papers") or []
        papers = author.get("papers") or []

        if index == 0:
            visible_related_papers = related_papers[:LLM_TARGET_AUTHOR_PAPER_LIMIT]
            author["related_papers"] = visible_related_papers
            if "papers" in author:
                author["papers"] = papers[:LLM_TARGET_AUTHOR_PAPER_LIMIT]
        else:
            visible_related_papers = []
            author["related_papers"] = []
            if "papers" in author:
                author["papers"] = []

        if "paper_count_in_results" in author:
            author["paper_count_in_results"] = len(visible_related_papers)

    return llm_details


def build_field_search_llm_details(author_details: List[dict]) -> List[dict]:
    """Only expose the old top-10 author slice to the answer model."""
    return copy.deepcopy((author_details or [])[:LLM_AUTHOR_TOP_K])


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
    #验证decision是否为field_search, name_search, ID_search
    if decision not in ['field_search', 'name_search', 'ID_search']:
        decision = 'need_clarification'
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
    query_expanded,search_results = paper_search(query=query, top_k=FIELD_SEARCH_FRONTEND_PAPER_TOP_K, test_mode=False)
    author_details = author_rerank(
        paper_results=search_results,
        original_query=query,
        max_authors=FRONTEND_AUTHOR_LIMIT,
    )
    llm_author_details = author_rerank(
        paper_results=search_results[:FIELD_SEARCH_LLM_PAPER_TOP_K],
        original_query=query,
        max_authors=LLM_AUTHOR_TOP_K,
    )
    state["conversation"]["query_expansion"] = query_expanded
    state["conversation"]["original_query"] = query
    state["search"]["author_details"] = author_details
    state["search"]["llm_author_details"] = build_field_search_llm_details(llm_author_details)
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
    search_result = search_author_by_name(
        author_name=name,
        top_k=FRONTEND_AUTHOR_LIMIT,
        target_paper_limit=FRONTEND_TARGET_AUTHOR_PAPER_LIMIT,
        related_paper_limit=FRONTEND_RELATED_AUTHOR_PAPER_LIMIT,
        test_mode=False,
    )
    if search_result["results"] == [] and search_result["candidates"] == []:
        # 情况2：没有结果，发送 AIMessage 说明查找失败，然后 Interrupt 等待用户新输入
        state["conversation"]["messages"].append(AIMessage(content=f"未找到姓名包含 '{name}' 的学者，请重新检索。"))
        state["search"]["need_selection"] = False
        state["search"]["candidates"] = []
        state["search"]["author_details"] = []
        state["search"]["llm_author_details"] = []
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
        state["search"]["llm_author_details"] = build_author_lookup_llm_details(search_result["results"])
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
    search_result = author_search(
        scholar_id=id,
        top_k=FRONTEND_AUTHOR_LIMIT,
        target_paper_limit=FRONTEND_TARGET_AUTHOR_PAPER_LIMIT,
        related_paper_limit=FRONTEND_RELATED_AUTHOR_PAPER_LIMIT,
        test_mode=False,
    )
    if search_result == []:
        state["search"]["author_details"] = []
        state["search"]["llm_author_details"] = []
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
        state["search"]["llm_author_details"] = build_author_lookup_llm_details(search_result)
        return Command(goto="generate_response_node", update=state)
        
@traceable(run_type="tool", name="Clarification Node")
def clarification_node(state: BaseState) -> Command[Literal["route_node"]]:
    """澄清节点：处理用户的澄清请求。"""
    # 从消息历史中提取最新的 HumanMessage
    latest_message = state["conversation"]["messages"][-1]
    if isinstance(latest_message, HumanMessage):
        ensure_llms_initialized()
        state["conversation"]["progress"] = {
            "step": "clarification_node",
            "status": "processing",
            "message": "正在生成澄清问题...",
            "data": {"user_input": latest_message.content}
        }
        # 系统提示词：用于生成澄清问题
        clarification_system = SystemMessage(content="""你是一个专业的学术研究助手，负责帮助用户找到相关领域的学者或特定学者的信息。当用户的输入不够明确或路由模型无法确定用户的具体意图时，你需要生成针对性的澄清问题，引导用户提供更明确的信息。请分析用户的对话，生成相应的澄清问题：
            1. 如果用户输入可能是学者姓名但不完整或模糊（如"张老师"、"李教授"等），请询问用户学者的完整姓名
            2. 如果用户输入可能是学工号但格式不明确或不完整，请询问用户完整的学工号
            3. 如果用户输入可能是研究领域但过于宽泛或模糊（如"人工智能"、"文学研究"等），请询问用户更具体的研究方向
            4. 如果用户输入完全无法理解或与学术搜索无关：
            - 请友好地引导用户提供与学术搜索相关的信息
            - 例如："我是一个学术研究助手，可以帮您找到特定学者或相关研究领域的学者信息。请问您是想查找特定学者（请提供姓名或学工号），还是想了解某个研究领域的学者（请提供具体研究方向）？"
            请确保你的澄清问题：
            - 简洁明了，直接针对用户的输入
            - 保持专业、友好的语气
            - 提供具体的示例，帮助用户理解如何回答
            - 不要包含任何与任务无关的信息
            """)
        clarification_human = HumanMessage(content=latest_message.content)
        clarification_response = llm2.invoke([clarification_system, clarification_human])
        clarification_question = clarification_response.content.strip()
        state["conversation"]["messages"].append(AIMessage(content=clarification_question))
        user_response = interrupt({"type": "clarification"})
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
    search_state = state["search"]
    author_details_for_llm = search_state.get("llm_author_details") or search_state.get("author_details", [])
    author_details = author_details_for_llm[:LLM_AUTHOR_TOP_K]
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
        返回结果不要使用latex格式，结果不要带**，使用自然语言回答。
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
            "llm_author_details": [],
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
