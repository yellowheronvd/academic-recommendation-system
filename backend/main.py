from typing import Annotated, TypedDict, List, Optional, Literal
from langchain_core.messages import add_messages, HumanMessage, SystemMessage
import operator
from langchain.chat_models import init_chat_model
import os
class AgentState(TypedDict):
    """定义智能体工作流的状态。"""
    # 消息历史：存储用户和系统的对话，用于短期记忆和多轮对话
    messages: Annotated[list, add_messages]
    # 用户原始输入
    user_query: str
    # 路由决策结果：'field_search', 'name_search', 'need_clarification'
    route_decision: Optional[str]
    # 追问澄清的问题（如果需要）
    clarification_question: Optional[str]
    # 从检索模块获取的原始教师列表
    retrieved_professors: List[dict]
    # 经过重排模块处理后的最终推荐列表
    reranked_professors: List[dict]
    # 当前对话轮次或步骤
    current_step: str
    # 标记是否需要重新检索 (例如用户说"换一个方向")
    need_reretrieve: bool

from langgraph.graph import StateGraph, END
from typing import Dict
llm = init_chat_model(
    "qwen-plus",
    model_provider="openai",
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    api_key= os.getenv("DASHSCOPE_API_KEY"),
    temperature=0.0
)
def route_node(state: AgentState) -> Dict:
    """
    路由节点：使用大模型分析用户查询，决定下一步是领域检索、姓名检索还是需要澄清。
    
    返回示例：
    {
        "route_decision": "field_search",
        "current_step": "routed_to_field"
    }
    """
    # 提取 state['messages'] 中的最新用户输入
    last_message = state['messages'][-1].content if state['messages'] else state.get('user_query', "")
    
    # 构建提示词，让大模型判断意图
    system_prompt = SystemMessage(content="""
你是一个专业的意图分析助手，负责分析用户寻找教授的需求。请分析用户输入的意图，并按以下规则分类：

1. 如果用户明确提到了具体的教授姓名（如"张三教授"、"李老师"、"某某"等），分类为 "name_search"
2. 如果用户描述了具体的研究方向或领域（如"机器学习"、"生物信息学"、"计算机视觉"等），分类为 "field_search"  
3. 如果用户表达模糊、不具体,或者使用了宽泛的、已成为公共话语的概念性词汇，容易导致学科偏差，需要进一步澄清，分类为 "need_clarification"

可选行动：
- need_clarification:需要追问澄清问题
- field_search:进行领域检索
- name_search:进行姓名检索

只返回行动名称，不要解释。
""")
    
    human_prompt = HumanMessage(content=f"用户输入: {last_message}")
    
    # 调用大模型进行意图分析
    response = llm.invoke([system_prompt, human_prompt])
    decision = response.content.strip().lower()
        
    return {
        "route_decision": decision,
        "current_step": f"routed_to_{decision}",
    }

def clarification_node(state: AgentState) -> Dict:
    """
    追问澄清节点：当用户查询模糊时，生成澄清问题。
    调用LLM生成更智能、更具体的问题。
    
    返回示例：
    {
        "clarification_question": "您指的'人工智能'是侧重于机器学习、计算机视觉还是自然语言处理？",
        "current_step": "awaiting_clarification"
    }
    """
    last_message = state['messages'][-1].content if state['messages'] else state.get('user_query', "")
    # 生成澄清问题
    clarification_system = SystemMessage(content="""
你是一个专业的学术咨询助手。用户提出了一个比较模糊需求，需要查找的词汇可能有学科偏差，你需要生成一个具体的问题来帮助用户明确他们的需求。
请根据用户的原始输入，生成一个清晰的澄清问题，引导用户提供具体的研究方向或教授姓名。
""")
    clarification_human = HumanMessage(content=f"用户输入: {last_message}")
    clarification_response = llm.invoke([clarification_system, clarification_human])
    clarification_question = clarification_response.content.strip()
    
    return {
        "clarification_question": clarification_question,
        "current_step": "awaiting_clarification"
    }

def field_search_node(state: AgentState) -> Dict:
    """
    领域检索节点：基于研究方向从论文数据库中检索相关教师。
    
    返回示例：
    {
        "retrieved_professors": [
            {"name": "张教授", "field": "机器学习", "score": 0.95, "papers": [...]},
            {"name": "李教授", "field": "计算机视觉", "score": 0.87, "papers": [...]}
        ],
        "current_step": "field_retrieved"
    }
    """
    # TODO: 实现领域检索逻辑
    # 1. 从 state 中提取查询关键词（可能来自原始查询或澄清后的回答）
    # 2. 查询向量数据库（如FAISS）或倒排索引
    # 3. 返回相关教师列表，附上相关性分数、代表作等
    
    # 模拟返回数据
    mock_results = [
        {"name": "张教授", "field": "机器学习", "affiliation": "计算机学院", "relevance_score": 0.95, "paper_count": 42},
        {"name": "李教授", "field": "计算机视觉", "affiliation": "信息学院", "relevance_score": 0.87, "paper_count": 38}
    ]
    
    return {
        "retrieved_professors": mock_results,
        "current_step": "field_retrieved"
    }

def name_search_node(state: AgentState) -> Dict:
    """
    姓名检索节点：根据教师姓名进行精确或模糊检索。
    需要处理同名消歧（利用院系、合作者等信息）。
    
    返回示例：
    {
        "retrieved_professors": [
            {"name": "王明", "field": "生物信息学", "affiliation": "生命科学学院", "confirmed": True}
        ],
        "current_step": "name_retrieved"
    }
    """
    # TODO: 实现姓名检索逻辑
    # 1. 从查询中提取姓名（可能包含"教授"、"老师"等后缀）
    # 2. 在教师数据库中进行匹配
    # 3. 如果存在同名，利用上下文（如提到的领域）进行消歧
    
    # 模拟返回数据
    mock_results = [
        {"name": "王明", "field": "生物信息学", "affiliation": "生命科学学院", "paper_count": 56}
    ]
    
    return {
        "retrieved_professors": mock_results,
        "current_step": "name_retrieved"
    }

def rerank_node(state: AgentState) -> Dict:
    """
    重排模块：对检索到的教师列表进行多维度重排序。
    考虑因素：相关性、学术影响力、近期活跃度、合作可能性等。
    
    返回示例：
    {
        "reranked_professors": [
            {"name": "张教授", "final_score": 0.92, "reason": "研究方向高度匹配且近期发表活跃"},
            {"name": "李教授", "final_score": 0.85, "reason": "领域匹配且有跨学科合作经验"}
        ],
        "current_step": "reranked"
    }
    """
    # TODO: 实现重排序算法
    # 1. 从 state['retrieved_professors'] 获取初始列表
    # 2. 应用排序模型（Learning-to-Rank）或加权规则
    # 3. 生成排序后的列表和简要理由
    
    professors = state.get('retrieved_professors', [])
    # 模拟一个简单的加权排序：相关性*0.6 + 论文数标准化*0.4
    for prof in professors:
        paper_score = min(prof.get('paper_count', 0) / 100, 1.0)  # 假设100篇为上限
        rel_score = prof.get('relevance_score', 0.5)
        prof['final_score'] = 0.6 * rel_score + 0.4 * paper_score
    
    reranked = sorted(professors, key=lambda x: x['final_score'], reverse=True)
    
    return {
        "reranked_professors": reranked[:5],  # 返回Top-5
        "current_step": "reranked"
    }

def generate_response_node(state: AgentState) -> Dict:
    """
    响应生成节点：根据当前状态和重排结果，生成最终回复。
    处理两种情况：1) 首次推荐总结；2) 基于对话历史的重新解释或进一步回答。
    
    返回示例（更新消息历史）：
    {
        "messages": [新增的AIMessage],
        "current_step": "response_generated"
    }
    """
    # TODO: 集成LLM生成自然、友好的回复
    # 1. 准备提示词，包含：用户查询、检索到的教师信息、对话历史
    # 2. 调用LLM生成格式化的推荐理由
    # 3. 将回复添加到 messages 中
    
    # 模拟回复
    top_prof = state.get('reranked_professors', [{}])[0] if state.get('reranked_professors') else {}
    response_content = f"为您找到{len(state.get('reranked_professors', []))}位相关老师。"
    if top_prof:
        response_content += f"其中最匹配的是{top_prof.get('name')}，研究方向是{top_prof.get('field')}。"
    
    # 注意：实际实现中，这里应构造一个 AIMessage 并添加到 messages 列表
    # 示例：state['messages'].append(AIMessage(content=response_content))
    
    return {
        "current_step": "response_generated"
        # 实际应用中，'messages' 字段会通过 Annotated 的 reducer 自动更新
    }

def should_continue(state: AgentState) -> Literal["clarification_node", "field_search_node", "name_search_node", "rerank_node", "generate_response_node", END]:
    """
    主路由决策函数：根据当前状态决定下一个节点。
    这个函数实现了你流程图中的复杂分支逻辑。
    """
    # 情况1：如果需要重新检索（例如用户说"换一个方向"），则回到路由节点
    if state.get('need_reretrieve'):
        return "route_node"
    
    # 情况2：根据路由决策决定路径
    decision = state.get('route_decision')
    
    if decision == "need_clarification":
        # 如果已经生成了澄清问题但尚未得到用户回答，停留在澄清环节
        # 这里简化处理：如果需要澄清，则进入澄清节点
        return "clarification_node"
    elif decision == "field_search":
        return "field_search_node"
    elif decision == "name_search":
        return "name_search_node"
    elif decision == "reranked":
        # 如果已完成重排，则生成回复
        return "generate_response_node"
    
    # 默认情况：生成响应后结束，或等待下一轮用户输入
    if state.get('current_step') == 'response_generated':
        return END
    else:
        # 如果未匹配任何条件，返回结束（安全回退）
        return END

def after_clarification_route(state: AgentState) -> str:
    """
    在用户回答澄清问题后，重新决定路径。
    在实际系统中，这里会分析用户的澄清回答，更新查询意图。
    """
    # 模拟：假设用户已回答，重新进行路由（在实际中会根据回答内容判断）
    return "route_node"

def reretrieve_node(state: AgentState) -> Dict:
    """处理用户要求重新检索的节点：设置 need_reretrieve 并返回更新状态。"""
    # 标记为需要重新检索，后续 should_continue 会让流程回到 route_node
    return {
        "need_reretrieve": True,
        "current_step": "reretrieve_requested"
    }

def after_response_decision(state: AgentState) -> str:
    """
    在生成回复后判断下一步：用户是否要求重新检索、继续追问澄清或结束对话。
    简单基于最后一条用户消息的关键词检测；生产环境应使用更稳健的意图识别（如LLM）。
    """
    last_msg = ""
    if state.get('messages'):
        try:
            last_msg = state['messages'][-1].content
        except Exception:
            last_msg = str(state['messages'][-1])
    # 检测用户表达不满意/换一组的关键词
    if any(k in last_msg for k in ["换", "不满意", "再来", "换一个", "重新检索"]):
        return "reretrieve_node"
    # 检测用户继续追问的关键词
    if any(k in last_msg for k in ["为什么", "请问", "能否", "如何", "详情", "更多信息", "能不能再说"]):
        return "clarification_node"
    return END

# 创建状态图实例
workflow = StateGraph(AgentState)

# 添加所有节点
workflow.add_node("route_node", route_node)
workflow.add_node("clarification_node", clarification_node)
workflow.add_node("field_search_node", field_search_node)
workflow.add_node("name_search_node", name_search_node)
workflow.add_node("rerank_node", rerank_node)
workflow.add_node("generate_response_node", generate_response_node)
workflow.add_node("reretrieve_node", reretrieve_node)

# 设置入口点：所有对话都从路由开始
workflow.set_entry_point("route_node")

# 添加条件边：这是实现动态工作流分支的关键
workflow.add_conditional_edges(
    "route_node",
    should_continue,
    {
        "clarification_node": "clarification_node",
        "field_search_node": "field_search_node", 
        "name_search_node": "name_search_node",
        END: END
    }
)

# 从澄清节点返回路由节点（以处理用户的澄清回答）
workflow.add_edge("clarification_node", "route_node")

# 添加检索后的线性流程
workflow.add_edge("field_search_node", "rerank_node")
workflow.add_edge("name_search_node", "rerank_node")
workflow.add_edge("rerank_node", "generate_response_node")
workflow.add_edge("generate_response_node", END)

# 在生成回复节点后，允许分支：重新检索 / 追问澄清 / 结束
workflow.add_conditional_edges(
    "generate_response_node",
    after_response_decision,
    {
        "reretrieve_node": "reretrieve_node",
        "clarification_node": "clarification_node",
        END: END
    }
)

# 重新检索节点直接回到路由以触发新的检索流程
workflow.add_edge("reretrieve_node", "route_node")
# 编译工作流
app = workflow.compile()

# 示例使用
if __name__ == "__main__":
    # 初始化状态
    initial_state = {
        "messages": [{"role": "human", "content": "我想找一个做机器学习的教授"}],
        "user_query": "我想找一个做机器学习的教授",
        "route_decision": None,
        "clarification_question": None,
        "retrieved_professors": [],
        "reranked_professors": [],
        "current_step": "start",
        "need_reretrieve": False
    }
    
    # 运行工作流
    result = app.invoke(initial_state)
    print("最终结果:", result)