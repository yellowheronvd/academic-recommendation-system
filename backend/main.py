from typing import TypedDict, List, Optional, Literal
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
import operator
from langchain.chat_models import init_chat_model
import os
from langgraph.graph import StateGraph, END
from langsmith import traceable
from langsmith.wrappers import wrap_openai
import json 
from dashscope import Generation 
from dotenv import load_dotenv 
load_dotenv() 
# 导入外部模块
from academic_paper_search import paper_search
from academic_author_search_by_name import search_author_by_name
from author_rerank import author_rerank

os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_API_KEY"] = os.getenv("langchain_API_KEY")



class AgentState(TypedDict):
    """定义智能体工作流的状态。"""
    # 消息历史：存储用户和系统的对话，用于短期记忆和多轮对话
    messages: List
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
    # 查询扩展结果
    query_expansion: Optional[str]
    # 原始查询
    original_query: Optional[str]
    # 作者详细信息列表（包含论文信息）
    author_details: List[dict]
    # 对话历史记录（用于前端显示）
    chat_history: List[dict]

from typing import Dict
#qwen-flash速度更快，用于路由节点以及判断用户是否需要澄清
#qwen-max用于生成对结果的总结概况，与用户对话
#qwen-plus用于生成追问问题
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
@traceable(run_type="tool", name="Route Node")
def route_node(state: AgentState) -> Dict:
    """
    路由节点：使用大模型分析用户查询，决定下一步是领域检索、姓名检索还是需要澄清。
    
    返回示例：
    {
        "route_decision": "field_search",
        "current_step": "routed_to_field",
        "original_query": "用户原始查询",
        "query_expansion": "扩展后的查询",
        "chat_history": [...]
    }
    """

    
    # 提取 state['messages'] 中的最新用户输入
    last_message = state['messages'][-1].content if state['messages'] else state.get('user_query', "")
    
    # 定义工具 
    tools = [ 
        { 
            "name": "field_search", 
            "description": "当你想查询某个研究领域时非常有用。", 
            "parameters": {} 
        }, 
        { 
            "name": "name_search", 
            "description": "当你想查询某个具体教授姓名时非常有用。", 
            "parameters": {} 
        }, 
        { 
            "name": "need_clarification", 
            "description": "当用户输入模糊或不明确时，需要进一步澄清。", 
            "parameters": {} 
        } 
    ] 
    import json
    tools_string = json.dumps(tools,ensure_ascii=False) 
    
    system_prompt = f"""你是一个专业的意图分析助手，负责分析用户寻找教授的需求。请分析用户输入的意图，并按以下规则分类： 

    1. 如果用户明确提到了具体的教授姓名（如"张三教授"、"李老师"、"某某"等），分类为 "name_search" 
    2. 如果用户描述了具体的研究方向或领域（如"机器学习"、"生物信息学"、"计算机视觉"等），分类为 "field_search"  
    3. 如果用户表达模糊、不具体,或者使用了宽泛的、已成为公共话语的概念性词汇，容易导致学科偏差，需要进一步澄清，分类为 "need_clarification" 

    可选行动： 
    - need_clarification:需要追问澄清问题 
    - field_search:进行领域检索 
    - name_search:进行姓名检索 

    只返回一个行动名称，不要解释。 
    {tools_string} 
    Response in INTENT_MODE.""" 
    
    messages = [ 
        {'role': 'system', 'content': system_prompt}, 
        {'role': 'user', 'content': last_message} 
        ] 
    response = Generation.call( 
        api_key=os.getenv("route_API_KEY"), 
        model="tongyi-intent-detect-v3", 
        messages=messages, 
        result_format="message" 
    ) 
    import re
    import json

    def parse_text(text):
        # 定义正则表达式模式来匹配 <tags>, <tool_call>, <content> 及其内容
        tags_pattern = r'<tags>(.*?)</tags>'
        tool_call_pattern = r'<tool_call>(.*?)</tool_call>'
        content_pattern = r'<content>(.*?)</content>'
        # 使用正则表达式查找匹配的内容
        tags_match = re.search(tags_pattern, text, re.DOTALL)
        tool_call_match = re.search(tool_call_pattern, text, re.DOTALL)
        content_match = re.search(content_pattern, text, re.DOTALL)
        # 提取匹配的内容，如果没有匹配到则返回空字符串
        tags = tags_match.group(1).strip() if tags_match else ""
        tool_call_str = tool_call_match.group(1).strip() if tool_call_match else ""
        tool_call = json.loads(tool_call_str) if tool_call_str else []
        content = content_match.group(1).strip() if content_match else ""
        # 将提取的内容存储在字典中
        result = {
        "tags": tags,
        "tool_call": tool_call,
        "content": content
        }
        return result
    decision = parse_text(response).tool_call[0]['name']
    
    
    # 初始化或更新聊天历史
    chat_history = state.get('chat_history', [])
    chat_history.append({"role": "user", "content": last_message})
    
    return {
        "route_decision": decision,
        "current_step": f"routed_to_{decision}",
        "original_query": last_message,
        "chat_history": chat_history
    }

@traceable(run_type="tool", name="Clarification Node")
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

@traceable(run_type="tool", name="Field Search Node")
def field_search_node(state: AgentState) -> Dict:
    """
    领域检索节点：基于研究方向从论文数据库中检索相关教师。
    调用外部paper_search函数获取论文结果，然后调用author_rerank函数获取重排后的作者列表。
    
    返回示例：
    {
        "retrieved_professors": [
            {"name": "张教授", "field": "机器学习", "score": 0.95, "papers": [...]},
            {"name": "李教授", "field": "计算机视觉", "score": 0.87, "papers": [...]}
        ],
        "author_details": [...],
        "current_step": "field_retrieved"
    }
    """
    # 从状态中获取查询信息
    query = state.get('original_query', '')
    expanded_query = state.get('query_expansion', '')
    
    # 数据库路径
    db_path = r"D:\hjf\academic-recommendation-system\backend\data\papers.db"
    
    # 调用外部paper_search函数获取论文结果
    paper_results = paper_search(db_path=db_path, query=expanded_query, top_k=100, test_mode=False)
    
    # 调用author_rerank函数获取重排后的作者列表
    author_details = author_rerank(db_path=db_path, paper_results=paper_results)
    
    # 构建retrieved_professors列表
    retrieved_professors = []
    for author in author_details:
        # 获取相关论文的关键词
        keywords_list = []
        for paper in author.get("related_papers", []):
            if paper.get("keywords"):
                keywords_list.append(paper["keywords"])
        
        # 构建字段信息
        field_str = ", ".join(keywords_list[:3]) if keywords_list else "相关领域"
        
        retrieved_professors.append({
            "name": author["name"],
            "field": field_str,
            "affiliation": author["department"],
            "relevance_score": author["search_score"],
            "paper_count": author["total_paper_count"],
            "id": author["id"]
        })
    
    return {
        "retrieved_professors": retrieved_professors,
        "author_details": author_details,
        "current_step": "field_retrieved"
    }

@traceable(run_type="tool", name="Name Search Node")
def name_search_node(state: AgentState) -> Dict:
    """
    姓名检索节点：根据教师姓名进行精确或模糊检索。
    需要处理同名消歧（利用院系、合作者等信息）。
    调用外部author_search函数获取作者结果。
    
    返回示例：
    {
        "retrieved_professors": [
            {"name": "王明", "field": "生物信息学", "affiliation": "生命科学学院", "confirmed": True}
        ],
        "author_details": [...],
        "current_step": "name_retrieved"
    }
    """
    # 从状态中获取查询信息
    query = state.get('original_query', '')
    
    # 数据库路径
    db_path = r"D:\hjf\academic-recommendation-system\backend\data\papers.db"
    
    # 简单处理：从查询中提取学者ID（假设查询中包含学者ID）
    import re
    scholar_id_match = re.search(r'(\d+)', query)
    scholar_id = scholar_id_match.group(1) if scholar_id_match else None
    
    # 调用外部author_search函数获取作者结果
    author_results = search_author_by_name(db_path=db_path, scholar_id=scholar_id, top_k=10, test_mode=False)
    
    # 构建retrieved_professors和author_details列表
    retrieved_professors = []
    author_details = []
    
    for result in author_results:
        scholar_id_result, name, department, paper_count, llm_explain, distance = result
        
        # 构建retrieved_professors项
        retrieved_professors.append({
            "name": name,
            "field": "相关领域",  # 这里可以根据需要从其他地方获取具体领域
            "affiliation": department,
            "relevance_score": 1.0 - distance,  # 将距离转换为相关性分数
            "paper_count": paper_count,
            "id": scholar_id_result
        })
        
        # 构建author_details项
        author_details.append({
            "name": name,
            "id": scholar_id_result,
            "department": department,
            "total_paper_count": paper_count,
            "llm_explain": llm_explain,
            "search_score": 1.0 - distance,
            "related_papers": []  # 这里可以根据需要从其他地方获取相关论文
        })
    
    return {
        "retrieved_professors": retrieved_professors,
        "author_details": author_details,
        "current_step": "name_retrieved"
    }

    """
    重排模块：对检索到的教师列表进行多维度重排序。
    考虑因素：相关性、学术影响力、近期活跃度、合作可能性等。
    直接使用author_details中的数据进行重排。
    
    返回示例：
    {
        "reranked_professors": [
            {"name": "张教授", "final_score": 0.92, "reason": "研究方向高度匹配且近期发表活跃"},
            {"name": "李教授", "final_score": 0.85, "reason": "领域匹配且有跨学科合作经验"}
        ],
        "current_step": "reranked"
    }
    """
    # 从状态中获取数据
    author_details = state.get('author_details', [])
    
    # 直接使用author_details中的search_score进行排序
    reranked_professors = []
    
    for author in author_details:
        # 构建重排后的教授信息
        prof = {
            "name": author.get("name", ""),
            "field": "相关领域",  # 这里可以根据需要从author_details中获取具体领域
            "affiliation": author.get("department", ""),
            "final_score": author.get("search_score", 0.0),
            "reason": "基于论文相关性和学术影响力的综合评分",
            "paper_count": author.get("total_paper_count", 0)
        }
        reranked_professors.append(prof)
    
    # 按final_score排序
    reranked_professors = sorted(reranked_professors, key=lambda x: x['final_score'], reverse=True)
    
    # 返回Top-5
    return {
        "reranked_professors": reranked_professors[:5],
        "current_step": "reranked"
    }

@traceable(run_type="tool", name="Generate Response Node")
def generate_response_node(state: AgentState) -> Dict:
    """
    响应生成节点：根据当前状态和重排结果，生成最终回复。
    处理两种情况：1) 首次推荐总结；2) 基于对话历史的重新解释或进一步回答。
    模拟调用外部响应生成函数获取结果。
    
    返回示例（更新消息历史）：
    {
        "messages": [新增的AIMessage],
        "chat_history": [更新后的聊天历史],
        "current_step": "response_generated"
    }
    """
    # 模拟调用外部响应生成函数
    def external_generate_response(state: AgentState) -> str:
        """模拟外部响应生成函数"""
        # 实际应用中，这里会调用真实的响应生成服务
        # 例如：调用LLM生成自然语言回复
        
        reranked_professors = state.get('reranked_professors', [])
        original_query = state.get('original_query', '')
        
        if not reranked_professors:
            return "抱歉，未找到相关的教授信息。请尝试使用更具体的关键词或换一个研究方向。"
        
        # 生成回复内容
        response_content = f"您好！根据您的查询 '{original_query}'，我为您找到{len(reranked_professors)}位相关的教授：\n\n"
        
        for i, prof in enumerate(reranked_professors, 1):
            response_content += f"{i}. {prof.get('name')} - {prof.get('field')}（{prof.get('affiliation')}）\n"
            response_content += f"   匹配度：{prof.get('final_score', 0):.2f} - {prof.get('reason', '研究方向相关')}\n\n"
        
        response_content += "您可以在左侧查看详细的作者信息和相关论文。如果您对结果不满意，可以告诉我您的具体需求，我会为您重新检索。"
        
        return response_content
    
    # 生成回复内容
    response_content = external_generate_response(state)
    
    # 更新聊天历史
    chat_history = state.get('chat_history', [])
    chat_history.append({"role": "assistant", "content": response_content})
    
    # 更新消息历史
    from langchain_core.messages import AIMessage
    messages = state.get('messages', [])
    messages.append(AIMessage(content=response_content))
    
    return {
        "messages": messages,
        "chat_history": chat_history,
        "current_step": "response_generated"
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

@traceable(run_type="tool", name="Reretrieve Node")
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
        "route_node": "route_node",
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
        "messages": [HumanMessage(content="我想找一个做机器学习的教授")],
        "user_query": "我想找一个做机器学习的教授",
        "route_decision": None,
        "clarification_question": None,
        "retrieved_professors": [],
        "reranked_professors": [],
        "current_step": "start",
        "need_reretrieve": False,
        "query_expansion": None,
        "original_query": None,
        "author_details": [],
        "chat_history": []
    }
    
    # 运行工作流
    result = app.invoke(initial_state)
    print("最终结果:", result)
    
    # 打印聊天历史
    print("\n聊天历史:")
    for msg in result.get('chat_history', []):
        print(f"{msg['role']}: {msg['content']}")
    
    # 打印作者详细信息
    print("\n作者详细信息:")
    for author in result.get('author_details', [])[:2]:  # 只打印前两个作者的详细信息
        print(f"姓名: {author['name']}")
        print(f"院系: {author['department']}")
        print(f"简介: {author.get('llm_explain', '暂无简介')}")
        print(f"论文数量: {author['total_paper_count']}")
        print("----")