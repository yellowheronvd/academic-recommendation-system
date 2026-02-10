from typing import TypedDict, List, Optional, Literal , Annotated
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain.chat_models import init_chat_model
from langgraph.graph.message import add_messages
import os
from langgraph.graph import StateGraph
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
    current_step: Optional[str]  # 当前对话步骤
    original_query: Optional[str]  # 原始查询
    query_expansion: Optional[str]  # 查询扩展结果
                                    
class RouteState(TypedDict):
    """路由相关状态。"""
    route_decision: Optional[str]  # 路由决策结果：'field_search', 'name_search', 'id_search','need_clarification'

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
    if llm1 is None or llm2 is None or llm3 is None:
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
    decision, params = intent_detect(last_user_message)
    #验证decision是否为field_search, name_search, ID_search
    if decision not in ['field_search', 'name_search', 'ID_search']:
        decision = 'need_clarification'
    state["route"]["route_decision"] = decision
    if decision == 'name_search':
        state["author"]["name"] = params
    elif decision == 'ID_search':
        state["author"]["id"] = params
    return state

@traceable(run_type="tool", name="Field Search Node")
def field_search_node(state: BaseState) -> Command[Literal["generate_response_node"]]:
    """领域搜索节点：根据用户输入的研究领域进行搜索。"""
    ensure_llms_initialized()
    query = state["conversation"]["messages"][-1].content
    query_expanded,search_results = paper_search(query)
    author_details = author_rerank(paper_results=search_results, original_query=query)
    # 构建retrieved_professors列表
    retrieved_professors = []
    for author in author_details:
        retrieved_professors.append({
            "name": author["name"],
            "affiliation": author["department"],
            "relevance_score": author["search_score"],
            "paper_count": author["total_paper_count"],
            "id": author["id"]
        })
    state["conversation"]["query_expansion"] = query_expanded
    state["search"]["author_details"] = retrieved_professors
    return Command(goto="generate_response_node", update=state) 

@traceable(run_type="tool", name="Name Search Node")
def name_search_node(state: BaseState) -> Command[Literal["route_node", "generate_response_node", "__interrupt__"]]:
    """姓名搜索节点：根据用户输入的作者姓名进行搜索。"""
    ensure_llms_initialized()
    name = state["author"]["name"]
    try:
        search_result = search_author_by_name(author_name=name, top_k=10, test_mode=False)
        if not search_result["results"] and not search_result["candidates"]:
            # 情况2：没有结果，发送 AIMessage 说明查找失败，然后 Interrupt 等待用户新输入
            state["conversation"]["messages"].append(AIMessage(content=f"未找到姓名包含 '{name}' 的学者，请重新检索。"))
            state["search"]["need_selection"] = False
            state["search"]["candidates"] = []
            state["search"]["author_details"] = []
            # Interrupt 等待用户新输入
            user_input = interrupt({"type": "search_failed"})
            # 用户输入后，将输入作为新的 HumanMessage 添加到消息历史
            state["conversation"]["messages"].append(HumanMessage(content=user_input))
            # 回到 route_node 处理新输入
            return Command(goto="route_node", update=state)
        elif search_result["need_selection"]:
            # 情况3：重名作者，构建候选列表作为 AIMessage 返回，并 Interrupt 等待用户回复
            candidates = search_result["candidates"]
            candidate_list = "\n".join([
                f"{c['index']}. 姓名: {c['name']}, 部门: {c['department']}, 论文数量: {c['paper_count']}, 学者ID: {c['scholar_id']}"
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
    except Exception as e:
        # 情况4：搜索过程中发生异常，发送 AIMessage 说明查找失败，然后 Interrupt 等待用户新输入
        state["conversation"]["messages"].append(AIMessage(content=f"姓名搜索过程中发生错误：{str(e)}，请重新输入。"))
        # Interrupt 等待用户新输入
        user_input = interrupt({"type": "search_failed"})
        # 用户输入后，将输入作为新的 HumanMessage 添加到消息历史
        state["conversation"]["messages"].append(HumanMessage(content=user_input))
        # 回到 route_node 处理新输入
        return Command(goto="route_node", update=state)

@traceable(run_type="tool", name="ID Search Node")
def id_search_node(state: BaseState) -> Command[Literal["route_node", "generate_response_node", "__interrupt__"]]:
    """ID搜索节点：根据用户输入的作者ID进行搜索。"""
    ensure_llms_initialized()
    id = state["author"]["id"]
    try:
        # 调用 author_search 函数获取搜索结果
        search_result = author_search(scholar_id=id, top_k=50, test_mode=False)
        if not search_result:
            # 情况1：没有结果，发送 AIMessage 说明查找失败，然后 Interrupt 等待用户新输入
            state["conversation"]["messages"].append(AIMessage(content=f"未找到学工号为 '{id}' 的学者，请确认学工号是否正确，或尝试其他搜索方式。"))
            # Interrupt 等待用户新输入
            user_input = interrupt({"type": "search_failed"})
            # 用户输入后，将输入作为新的 HumanMessage 添加到消息历史
            state["conversation"]["messages"].append(HumanMessage(content=user_input))
            # 回到 route_node 处理新输入
            return Command(goto="route_node", update=state)
        else:
            # 情况2：找到结果，将结果放入 author_details，然后转到 generate_response_node
            author_details = []
            for result in search_result:
                author_details.append({
                    "id": result[0],  # scholar_id
                    "name": result[1],  # name
                    "department": result[2],  # department
                    "paper_count": result[3],  # paper_count
                    "llm_explain": result[4],  # llm_explain
                    "distance": result[5]  # distance
                })
            state["search"]["author_details"] = author_details
            return Command(goto="generate_response_node", update=state)
    except Exception as e:
        # 情况3：搜索过程中出现错误，发送 AIMessage 说明错误，然后 Interrupt 等待用户新输入
        error_message = f"搜索学工号 '{id}' 时出现错误: {str(e)}"
        state["conversation"]["messages"].append(AIMessage(content=error_message))
        state["search"]["need_selection"] = False
        state["search"]["candidates"] = []
        state["search"]["author_details"] = []
        # Interrupt 等待用户新输入
        user_input = interrupt({"type": "search_error"})
        # 用户输入后，将输入作为新的 HumanMessage 添加到消息历史
        state["conversation"]["messages"].append(HumanMessage(content=user_input))
        # 回到 route_node 处理新输入
        return Command(goto="route_node", update=state)

@traceable(run_type="node", name="Clarification Node")
def clarification_node(state: BaseState) -> Command[Literal["route_node", "__interrupt__"]]:
    """澄清节点：处理用户的澄清请求。"""
    # 从消息历史中提取最新的 HumanMessage
    latest_message = state["conversation"]["messages"][-1]
    if isinstance(latest_message, HumanMessage):
        ensure_llms_initialized()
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
        return Command(goto="route_node", update=state)
    else:
        # 如果最新消息不是 HumanMessage，说明状态异常，返回错误信息
        return Command(goto="generate_response_node", update=state)

@traceable(run_type="llm", name='Generate Response Node')
def generate_response_node(state: BaseState) -> Command[Literal["route_node"]]:
    """生成响应节点：根据用户输入和搜索结果生成最终的响应。"""
    ensure_llms_initialized()
    # 获取作者详细信息，只取前10个
    author_details = state.get('author_details', [])[:10]
    #将最近的几条消息提取出来
    recent_messages = state["conversation"]["messages"][-5:]
    # 构建系统提示词
    system_prompt = SystemMessage(content="""你是一个专业的学术推荐助手，负责根据用户的输入和搜索结果生成最终的响应。请根据以下信息生成响应：
        1. 用户最近的对话历史：{recent_messages}
        2. 搜索到的前10条作者详细信息：{author_details}
        3. 用户的原始输入：{user_input}
        如果用户输入的是领域相关，则总结并推荐最相关的学者作者，如果用户输入的是学工号或姓名，则返回的第一个作者是搜索的作者，其余作者为相关作者，总结第一个作者的研究方向和研究内容。
        """.format(
        recent_messages=recent_messages,
        author_details=author_details,
        user_input=latest_message.content
        ))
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
    "name_search_node",
    lambda state: state["route"]["route_decision"] == "name_search",
    )
workflow.add_conditional_edges(
    "route_node",
    "id_search_node",  # 注意：使用小写 id 与节点名保持一致
    lambda state: state["route"]["route_decision"] == "ID_search",
    )
workflow.add_conditional_edges(
    "route_node",
    "field_search_node",
    lambda state: state["route"]["route_decision"] == "field_search",
    )
workflow.add_conditional_edges(
    "route_node",
    "clarification_node",
    lambda state: state["route"]["route_decision"] == "need_clarification",
    )
workflow.add_edge("field_search_node", "generate_response_node")
workflow.add_conditional_edges(
    "name_search_node",
    "generate_response_node",
    )
workflow.add_conditional_edges(
    "id_search_node",
    "generate_response_node",
    )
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
        "conversation": {"messages": [HumanMessage(content=user_input)]},
        }
    # 运行应用
    for event in app.stream(initial_state, config={"configurable": {"thread_id": thread_id}}):
        print(event)