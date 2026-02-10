from typing import TypedDict, List, Optional, Literal
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain.chat_models import init_chat_model
import os
from langgraph.graph import StateGraph, END
from langgraph.types import interrupt, Command
from langsmith import traceable
import re
from dashscope import Generation 
from dotenv import load_dotenv 
load_dotenv() 
# 导入外部模块
from academic_paper_search import paper_search
from academic_author_search_by_name import search_author_by_name
from academic_author_search import author_search
from author_rerank import author_rerank

os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_API_KEY"] = os.getenv("langchain_API_KEY")



class AgentState(TypedDict):
    """定义智能体工作流的状态。"""
    # 消息历史：存储用户和系统的对话,用于短期记忆和多轮对话
    messages: List
    # 路由决策结果：'field_search', 'name_search', 'need_clarification'
    route_decision: Optional[str]
    # 从检索模块获取的原始教师列表
    retrieved_professors: List[dict]
    # 当前对话轮次或步骤
    current_step: Optional[str]
    # 标记是否需要重新检索 (例如用户说"换一个方向")
    need_reretrieve: Optional[bool]
    # 查询扩展结果
    query_expansion: Optional[str]
    # 原始查询
    original_query: Optional[str]
    # 作者详细信息列表（包含论文信息）
    author_details: List[dict]
    # 从路由节点提取的作者姓名
    name: Optional[str]
     # 从路由节点提取的作者学工号
    id: Optional[str]
    # 是否需要作者选择
    need_author_selection: Optional[bool]
    # 作者候选列表
    author_candidates: List[dict]
    # 用户选择的作者索引
    selected_author_index: Optional[int]

from typing import Dict
#qwen-flash速度更快,用于判断用户是否需要澄清
#qwen-max用于生成对结果的总结概况
#qwen-plus用于与用户对话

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

@traceable(run_type="tool", name="Route Node")
def route_node(state: AgentState) -> Dict:
    """
    路由节点：使用大模型分析用户查询,决定下一步是领域检索、姓名检索还是需要澄清。
    
    返回示例：
    {
        "route_decision": "field_search",
        "current_step": "routed_to_field",
        "original_query": "用户原始查询",
        "chat_history": [...]
    }
    """
    # 提取 state['messages'] 中的所有人类消息
    from langchain_core.messages import HumanMessage
    human_messages = [msg.content for msg in state.get('messages', []) if isinstance(msg, HumanMessage)]
    
    # 初始化 last_message
    if human_messages:
        last_message = human_messages[-1]
    else:
        last_message = state.get('user_query', "")
    
    # 检查是否需要处理作者选择
    if state.get('need_author_selection', False):
        # 检查最新的消息是否是数字（可能是作者选择）
        import re
        if re.fullmatch(r'\d+', last_message):
            # 处理作者选择
            try:
                choice = int(last_message)
                author_candidates = state.get('author_candidates', [])
                if 1 <= choice <= len(author_candidates):
                    selected_candidate = author_candidates[choice - 1]
                    scholar_id = selected_candidate['scholar_id'].split('_')[1]  # 提取没有scholar_前缀的学工号
                    
                    # 传递学工号给id_search_node
                    return {
                        "route_decision": "ID_search",
                        "ID": scholar_id,
                        "need_author_selection": False,
                        "current_step": "author_selected",
                        "original_query": f"选择了{selected_candidate['name']} - {selected_candidate['department']}",
                        "chat_history": state.get('chat_history', [])
                    }
            except (ValueError, IndexError):
                pass
        
        # 如果不是数字选择，返回 author_selection_node
        return {
            "route_decision": "name_search",
            "current_step": "routed_to_author_selection",
            "original_query": last_message,
            "chat_history": state.get('chat_history', [])
        }
    
    # 检查最新的消息是否是数字（可能是作者选择）
    import re
    if re.fullmatch(r'\d+', last_message):
        # 检查是否有作者候选列表
        if state.get('author_candidates'):
            # 如果是数字选择，直接处理作者选择
            try:
                choice = int(last_message)
                author_candidates = state.get('author_candidates', [])
                if 1 <= choice <= len(author_candidates):
                    selected_candidate = author_candidates[choice - 1]
                    scholar_id = selected_candidate['scholar_id'].split('_')[1]  # 提取没有scholar_前缀的学工号
                    
                    # 传递学工号给id_search_node
                    return {
                        "route_decision": "ID_search",
                        "ID": scholar_id,
                        "current_step": "author_selected",
                        "original_query": f"选择了{selected_candidate['name']} - {selected_candidate['department']}",
                        "chat_history": state.get('chat_history', [])
                    }
            except (ValueError, IndexError):
                pass
    
    # 保存最新的用户输入用于查询扩展
    latest_user_input = last_message
    
    # 如果有多条人类消息，将它们组合起来以保持对话连贯性
    if len(human_messages) > 1:
        # 只使用最近的两条人类消息，以避免上下文过长
        context_messages = "\n".join([f"用户: {msg}" for msg in human_messages[-2:]])
        last_message = f"{context_messages}\n\n最新用户输入: {last_message}"
    
    # 定义工具 
    tools = [
        { 
            "name": "field_search", 
            "description": "当用户提供明确的研究方向或领域关键词时使用此工具。", 
            "parameters": {}
        }, 
        {
            "name": "ID_search", 
            "description": "当用户提供有效的学工号时使用此工具。",
            "parameters": {
                "type": "object",
                "properties": {
                    "ID": {
                        "type": "string",
                        "description": "学工号，格式如MG1436029、0102002、DG0414018等",
                    }
                },
                "required": ["ID"]
            } 
        },
        { 
            "name": "name_search", 
            "description": "当用户提供了明确的教授姓名时使用此工具。", 
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "教授姓名，去除职务等修饰词，如'张三'、'李四'等",
                    }
                },
                "required": ["name"]
            } 
        }, 
        { 
            "name": "need_clarification", 
            "description": "当你明确认为用户输入模糊或不明确时，必须要进一步澄清具体需求时使用此工具。", 
            "parameters": {} 
        } 
    ] 

    import json
    tools_string = json.dumps(tools,ensure_ascii=False) 
    
    system_prompt = f"""你是一个专业的意图分析助手，负责分析用户寻找学者的需求。请分析用户输入的意图，并按以下规则分类：

    1. 如果用户明确提到了具体的学者姓名（如"张三"、"李某某老师"、"王xx教授"等），注意历史人物姓名文学作者姓名等不属于学者姓名，分类为 "name_search"
    2. 如果用户输入的是学工号（如"MG1436029"、"0102002"、"MF103301"、"DG0414018"等），分类为 "ID_search"
    3. 如果用户描述了具体的研究方向或领域（如"机器学习"、"生物信息学"、"计算机视觉"等），或者偏差只是存在相近的一级学科下，不需要澄清，分类为 "field_search"
    4. 如果用户表达模糊、不具体，或者使用了宽泛的概念性词汇，容易导致很大领域的学科偏差，或没有输入老师姓名，输入的姓名不完整，需要进一步澄清，分类为 "need_clarification"

    可选行动：
    - need_clarification: 需要追问澄清问题
    - ID_search: 根据学工号检索
    - field_search: 根据用户描述的研究方向或领域进行检索
    - name_search: 根据姓名检索

    The tools you can use are as follows:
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
    def parse_text(text):
        # 定义正则表达式模式来匹配 <tags>, <tool_call>, <content> 及其内容
        tags_pattern = r'<tags>(.*?)</tags>'
        tool_call_pattern = r'<tool_call>(.*?)</tool_call>'
        content_pattern = r'<content>(.*?)</content>'
        # 使用正则表达式查找匹配的内容
        tags_match = re.search(tags_pattern, text, re.DOTALL)
        tool_call_match = re.search(tool_call_pattern, text, re.DOTALL)
        content_match = re.search(content_pattern, text, re.DOTALL)
        # 提取匹配的内容,如果没有匹配到则返回空字符串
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
    res = parse_text(response.output.choices[0].message.content)
    try:
        params = res.get('tool_call')[0].get('arguments')
    except:
        params = {}
    
    if 'name_search' in str(res):
        decision = 'name_search'
    elif 'ID_search' in str(res):
        decision = 'ID_search'
    elif 'field_search' in str(res):
        decision = 'field_search'
    elif 'need_clarification' in str(res):
        decision = 'need_clarification'
    else:
        try:
            decision = res.get('tool_call')[0].get('name')
        except:
            decision = res.get('content')
    
    # 初始化或更新聊天历史
    chat_history = state.get('chat_history', [])
    chat_history.append({"role": "user", "content": last_message})
    
    # 构建返回值，包含提取的参数
    return_value = {
        "route_decision": decision,
        "current_step": f"routed_to_{decision}",
        "original_query": latest_user_input,
        "chat_history": chat_history
    }
    
    # 如果有参数，添加到返回值中
    if params:
        # 处理ID参数名大小写问题，确保与AgentState定义一致
        return_value.update(params)
    
    return return_value

@traceable(run_type="tool", name="Clarification Node")
def clarification_node(state: AgentState) -> Dict:
    """
    追问澄清节点：当用户查询模糊时,生成澄清问题。或当用户输入的姓名不完整时,生成澄清问题。
    也处理检索失败的情况，如搜索学工号或姓名没有返回结果时。
    对于检索失败的情况，直接返回固定的澄清问题，不用走大模型。
    
    返回示例：
    {
        "clarification_question": "您指的'人工智能'是侧重于机器学习、计算机视觉还是自然语言处理？",
        "current_step": "awaiting_clarification"
    }
    """
    # 提取 state['messages'] 中的所有人类消息
    from langchain_core.messages import HumanMessage
    human_messages = [msg.content for msg in state.get('messages', []) if isinstance(msg, HumanMessage)]
    
    # 如果有人类消息，使用最新的一条；否则使用 user_query
    if human_messages:
        last_message = human_messages[-1]
        # 如果有多条人类消息，将它们组合起来以保持对话连贯性
        if len(human_messages) > 1:
            # 只使用最近的两条人类消息，以避免上下文过长
            context_messages = "\n".join([f"用户: {msg}" for msg in human_messages[-2:]])
            last_message = f"{context_messages}\n\n最新用户输入: {last_message}"
    else:
        last_message = state.get('user_query', "")
    
    # 检查是否是检索失败的情况
    is_retrieval_failure = state.get('retrieval_failure', False)
    
    if is_retrieval_failure:
        # 直接返回固定的澄清问题，不用走大模型
        # 检查输入是否为纯数字（学工号）
        import re
        if re.fullmatch(r'\d+', last_message):
            # 学工号检索失败
            clarification_question = f"未找到学工号为{last_message}的学者信息，请确认学工号是否正确，或提供学者的全名。"
        else:
            # 姓名检索失败
            clarification_question = f"未找到姓名为{last_message}的学者信息，请确认姓名是否正确，或提供学者的学工号。"
    else:
        # 确保语言模型已初始化
        ensure_llms_initialized()
        
        # 生成普通模糊查询的澄清问题
        clarification_system = SystemMessage(content="""
        你是一个专业的学术咨询助手。用户提出了一个比较模糊需求,需要查找的词汇可能有学科偏差,你需要生成一个具体的问题来帮助用户明确他们的需求。
        请根据用户的原始输入,生成一个清晰的澄清问题,引导用户提供具体的研究方向或教授姓名。
        请直接输出澄清问题,不要添加任何解释。
        请确保问题简洁明了,针对用户的特定输入,避免使用通用模板。
        示例：
         - 用户输入: "人工智能" -> 澄清问题: "您指的'人工智能'是侧重于机器学习、计算机视觉还是自然语言处理等技术方向的研究？还是指的其代表的哲学或社会学概念？"
         - 用户输入: "流动性" -> 澄清问题: "您指的'流动性'是指资源、人才、信息等的流通顺畅程度，还是金融市场中关于资产转换为现金的难易程度和速度的流动性？"
         - 用户输入: "闭环" -> 澄清问题: "您指的'闭环'是指管理流程中从计划、执行到检查、处理的完整循环，还是系统工程学中的反馈控制系统？"
         - 用户输入: "张教授" -> 澄清问题: "您指的'张教授'的全名是什么？"
        """)
        clarification_human = HumanMessage(content=f"用户输入: {last_message}")
        clarification_response = llm2.invoke([clarification_system, clarification_human])
        clarification_question = clarification_response.content.strip()
    
    # 更新聊天历史
    chat_history = state.get('chat_history', [])
    chat_history.append({"role": "assistant", "content": clarification_question})
    
    # 使用 interrupt() 暂停执行，等待用户输入
    user_response = interrupt({
        "question": clarification_question,
        "current_step": "awaiting_clarification"
    })
    
    # 更新状态，添加用户的回复
    updated_state = {
        "clarification_question": clarification_question,
        "current_step": "clarification_received",
        "chat_history": chat_history
    }
    
    # 将用户的回复添加到消息历史
    from langchain_core.messages import HumanMessage
    messages = state.get('messages', [])
    messages.append(HumanMessage(content=user_response))
    updated_state["messages"] = messages
    
    return updated_state

@traceable(run_type="tool", name="Field Search Node")
def field_search_node(state: AgentState) -> Dict:
    """
    领域检索节点：基于研究方向从论文数据库中检索相关教师。
    调用外部paper_search函数获取论文结果,然后调用author_rerank函数获取重排后的作者列表。
    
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
    
    # 数据库路径
    db_path = r"D:\hjf\academic-recommendation-system\backend\data\papers.db"
    
    # 调用外部paper_search函数获取论文结果
    query_expanded, paper_results = paper_search(db_path=db_path, query=query, top_k=30, test_mode=False)
    
    # 调用author_rerank函数获取重排后的作者列表，传递原始查询
    author_details = author_rerank(db_path=db_path, paper_results=paper_results, original_query=query)
    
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
        "query_expansion": query_expanded,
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
    
    # 获取从route_node提取的参数
    name = state.get('name', '')
    
    # 数据库路径
    db_path = r"D:\hjf\academic-recommendation-system\backend\data\papers.db"
    
    # 调用外部author_search函数获取作者结果
    search_result = search_author_by_name(db_path=db_path, author_name=name, top_k=10, test_mode=False)
    
    # 检查是否需要用户选择
    if search_result["need_selection"]:
        return {
            "need_author_selection": True,
            "author_candidates": search_result["candidates"],
            "current_step": "awaiting_author_selection"
        }
    
    # 检查是否检索失败
    author_results = search_result["results"]
    if not author_results:
        return {
            "retrieval_failure": True,
            "current_step": "retrieval_failed"
        }
    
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

@traceable(run_type="tool", name="Author Selection Node")
def author_selection_node(state: AgentState) -> Dict:
    """
    作者选择节点：当遇到重名情况时，生成选择问题并处理用户选择。
    选择有效后传递学工号给 id_search_node，选择无效时重新提示用户选择。
    
    返回示例：
    {
        "clarification_question": "找到多个同名学者，请选择您想了解的学者：\n张三 - 计算机学院 - 学工号：2020001 - 论文数量：100\n张三 - 电子工程学院 - 学工号：2020002 - 论文数量：80",
        "current_step": "awaiting_author_selection"
    }
    """
    # 检查是否已经有用户选择
    last_message = state['messages'][-1].content if state['messages'] else ""
    author_candidates = state.get('author_candidates', [])
    
    # 检查是否是用户的选择回复
    if state.get('need_author_selection', False):
        # 尝试解析用户输入的学工号
        import re
        # 提取学工号（假设学工号是数字或字母数字组合）
        id_match = re.search(r'\b\w+\b', last_message)
        
        if id_match:
            try:
                input_id = id_match.group(0)
                # 验证输入的学工号是否在候选列表中
                for candidate in author_candidates:
                    scholar_id = candidate['scholar_id'].split('_')[1]  # 提取没有scholar_前缀的学工号
                    if input_id == scholar_id:
                        # 传递学工号给id_search_node
                        return {
                            "ID": scholar_id,
                            "need_author_selection": False,
                            "current_step": "author_selected"
                        }
            except Exception:
                pass
        
        # 如果没有有效的选择，生成选择问题
        candidates_list = ""
        for candidate in author_candidates:
            scholar_id = candidate['scholar_id'].split('_')[1]  # 提取没有scholar_前缀的学工号
            candidates_list += f"{candidate['name']} - {candidate['department']} - 学工号：{scholar_id} - 论文数量：{candidate['paper_count']}\n"
        
        clarification_question = f"找到多个同名学者，请输入您想了解的学者的学工号：\n{candidates_list}\n请输入学工号（例如：2020001）"
        
        # 更新聊天历史
        chat_history = state.get('chat_history', [])
        chat_history.append({"role": "assistant", "content": clarification_question})
        
        # 使用 interrupt() 暂停执行，等待用户输入
        user_response = interrupt({
            "question": clarification_question,
            "current_step": "awaiting_author_selection",
            "candidates": author_candidates
        })
        
        # 尝试解析用户输入的学工号
        id_match = re.search(r'\b\w+\b', user_response)
        if id_match:
            try:
                input_id = id_match.group(0)
                # 验证输入的学工号是否在候选列表中
                for candidate in author_candidates:
                    scholar_id = candidate['scholar_id'].split('_')[1]  # 提取没有scholar_前缀的学工号
                    if input_id == scholar_id:
                        # 更新状态，添加用户的回复
                        updated_state = {
                            "ID": scholar_id,
                            "need_author_selection": False,
                            "current_step": "author_selected",
                            "chat_history": chat_history
                        }
                        
                        # 将用户的回复添加到消息历史
                        from langchain_core.messages import HumanMessage
                        messages = state.get('messages', [])
                        messages.append(HumanMessage(content=user_response))
                        updated_state["messages"] = messages
                        
                        return updated_state
            except Exception:
                pass
        
        # 如果输入无效，返回失败状态
        return {
            "current_step": "author_selection_failed",
            "chat_history": chat_history
        }
    
    # 默认返回
    return {
        "current_step": "author_selection_failed"
    }

@traceable(run_type="tool", name="ID Search Node")
def id_search_node(state: AgentState) -> Dict:
    """
    ID检索节点：根据教师ID进行精确检索。
    调用外部author_search函数获取作者结果。

    返回示例：
    {
        "retrieved_professors": [
            {"name": "张教授", "field": "相关领域", "affiliation": "计算机学院", "relevance_score": 1.0, "paper_count": 100, "id": "2212005"}
        ],
        "author_details": [...],
        "current_step": "id_retrieved"
    }
    """
    # 从状态中获取查询信息
    last_message = state['messages'][-1].content if state['messages'] else state.get('user_query', "")
    
    # 获取从route_node提取的参数
    scholar_id = state.get('ID', '')
    
    # 如果没有从参数中获取到ID，尝试从消息中提取
    if not scholar_id:
        id_match = re.search(r'(\d+)', last_message)
        scholar_id = id_match.group(1) if id_match else ""
    
    # 数据库路径
    db_path = r"D:\hjf\academic-recommendation-system\backend\data\papers.db"
    
    # 调用外部author_search函数获取作者结果
    try:
        author_results = author_search(db_path=db_path, scholar_id=scholar_id, top_k=10, test_mode=False)
        
        # 检查是否检索失败
        if not author_results:
            return {
                "retrieval_failure": True,
                "current_step": "retrieval_failed"
            }
    except ValueError:
        # 捕获无法找到学者的异常
        return {
            "retrieval_failure": True,
            "current_step": "retrieval_failed"
        }
    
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
            "id": scholar_id_result[8:]  # 去掉'scholar_'前缀
        })
        
        # 构建author_details项
        author_details.append({
            "name": name,
            "id": scholar_id_result[8:],  # 去掉'scholar_'前缀
            "department": department,
            "total_paper_count": paper_count,
            "llm_explain": llm_explain,
            "search_score": 1.0 - distance,
            "related_papers": []  # 这里可以根据需要从其他地方获取相关论文
        })
    
    return {
        "retrieved_professors": retrieved_professors,
        "author_details": author_details,
        "current_step": "id_retrieved"
    } 

@traceable(run_type="tool", name="Generate Response Node")
def generate_response_node(state: AgentState) -> Dict:
    """
    响应生成节点：根据当前状态和重排结果,生成最终回复。
    处理两种情况：1) 首次推荐总结；2) 基于对话历史的重新解释或进一步回答。
    调用llm3对检索结果进行总结，回答用户的问题，只取前10个作者的结果。
    
    返回示例（更新消息历史）：
    {
        "messages": [新增的AIMessage],
        "chat_history": [更新后的聊天历史],
        "current_step": "response_generated"
    }
    """
    # 确保语言模型已初始化
    ensure_llms_initialized()
    
    # 获取作者详细信息，只取前10个
    author_details = state.get('author_details', [])[:10]
    
    # 提取 state['messages'] 中的所有人类消息
    from langchain_core.messages import HumanMessage
    human_messages = [msg.content for msg in state.get('messages', []) if isinstance(msg, HumanMessage)]
    
    # 如果有人类消息，使用最新的一条作为 original_query
    # 如果有多条人类消息，将它们组合起来以保持对话连贯性
    if human_messages:
        original_query = human_messages[-1]
        # 如果有多条人类消息，将它们组合起来以保持对话连贯性
        if len(human_messages) > 1:
            # 只使用最近的两条人类消息，以避免上下文过长
            context_messages = "\n".join([f"用户: {msg}" for msg in human_messages[-2:]])
            original_query = f"{context_messages}\n\n最新用户输入: {original_query}"
    else:
        original_query = state.get('original_query', '')
    
    # 构建作者信息字符串
    authors_info = ""
    for i, author in enumerate(author_details, 1):
        authors_info += f"{i}. 姓名: {author.get('name')}\n"
        authors_info += f"   学工号: {author.get('id')}\n"
        authors_info += f"   院系: {author.get('department')}\n"
        authors_info += f"   论文数量: {author.get('total_paper_count')}\n"
        authors_info += f"   简介: {author.get('llm_explain', '暂无简介')}\n"
        authors_info += f"   匹配度: {author.get('search_score', 0):.2f}\n"
        
        # 添加相关论文信息
        related_papers = author.get('related_papers', [])
        if related_papers:
            authors_info += f"   相关论文: {len(related_papers)}篇\n"
            # 只展示前3篇最相关的论文
            for j, paper in enumerate(related_papers[:3], 1):
                authors_info += f"     {j}. {paper.get('title', '无标题')}\n"
                authors_info += f"       期刊/会议: {paper.get('venue', '未知')}\n"
                authors_info += f"       关键词: {paper.get('keywords', '无')}\n"
                authors_info += f"       发表时间: {paper.get('publish_time', '未知')}\n"
                authors_info += f"       相似度: {paper.get('similarity_score', 0):.2f}\n"
        
        authors_info += "\n"
    
    expanded_query = state.get('query_expansion', '')

    # 调用llm3生成总结
    summary_system = SystemMessage(content="""
    你是一个专业的学术咨询助手。根据用户的查询和检索到的学者信息，生成一个自然、友好的回复，总结检索结果并回答用户的问题。
    请直接输出回复内容，不要添加任何解释。
    请确保回复简洁明了，突出重点信息。
    """)
    summary_human = HumanMessage(content=f"""
    用户查询: {original_query}
    拓展后的查询: {expanded_query}

    检索到的学者信息（共{len(author_details)}位）:
    {authors_info}

    请根据以上信息，生成一个回复，总结检索结果并回答用户的问题。
    """)
    summary_response = llm3.invoke([summary_system, summary_human])
    response_content = summary_response.content.strip()
    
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
 

def should_continue(state: AgentState) -> Literal["clarification_node", "field_search_node", "name_search_node", "id_search_node", END]:
    """ 主路由决策函数：根据路由决策决定下一个节点。 """
    # 情况：根据路由决策决定路径
    decision = state.get('route_decision')
    if decision == "need_clarification":
        # 需要澄清,跳转到澄清节点生成澄清问题
        return "clarification_node"
    elif decision == "field_search":
        return "field_search_node"
    elif decision == "name_search":
        return "name_search_node"
    elif decision == "ID_search":
        return "id_search_node"
    
    # 如果未匹配任何条件,返回结束（安全回退）
    return END
    
def after_response_decision(state: AgentState) -> str:
    """
    在生成回复后判断下一步：用户是否要求重新检索、继续追问澄清或结束对话。
    使用llm2（qwen-flash）进行意图识别，提供更稳健的判断。
    """
    # 检查是否需要处理作者选择
    if state.get('need_author_selection', False):
        return "author_selection_node"
    
    # 获取最新的用户消息
    messages = state.get('messages', [])
    if not messages:
        return END
    
    last_message = messages[-1]
    
    # 检查最后一条消息是否是用户输入（HumanMessage）
    # 如果最后一条消息不是用户输入，说明用户还没有回复，应该结束工作流等待用户输入
    from langchain_core.messages import HumanMessage
    if not isinstance(last_message, HumanMessage):
        return END
    
    # 提取用户输入内容
    if hasattr(last_message, 'content'):
        user_input = last_message.content
    else:
        user_input = str(last_message)
    
    # 确保语言模型已初始化
    ensure_llms_initialized()
    
    # 使用llm2进行意图识别
    intent_system = SystemMessage(content="""
    你是一个专业的意图分析助手。根据用户的输入，判断用户的意图，并按以下规则分类：
    
    1. 如果用户要求重新检索、换一个方向、找其他的学者等，分类为 "reretrieve"
    2. 如果用户表示不清楚、不明白、需要更多解释或详细信息等，分类为 "clarification"
    3. 如果用户表示满意、感谢、结束对话等，分类为 "end"
    
    只返回一个分类名称，不要解释。
    可选行动：
    - reretrieve: 需要重新检索
    - clarification: 需要澄清
    - end: 结束对话
    """)
    intent_human = HumanMessage(content=f"用户输入: {user_input}")
    intent_response = llm2.invoke([intent_system, intent_human])
    intent = intent_response.content.strip().lower()
    
    # 根据意图返回对应的节点
    if intent == "reretrieve":
        # 直接返回route_node，因为should_continue会处理重新检索的逻辑
        return "route_node"
    elif intent == "clarification":
        return "clarification_node"
    else:
        return END

# 创建状态图实例
workflow = StateGraph(AgentState)

# 添加所有节点
workflow.add_node("route_node", route_node)
workflow.add_node("clarification_node", clarification_node)
workflow.add_node("field_search_node", field_search_node)
workflow.add_node("name_search_node", name_search_node)
workflow.add_node("id_search_node", id_search_node)
workflow.add_node("author_selection_node", author_selection_node)
workflow.add_node("generate_response_node", generate_response_node)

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
        "id_search_node": "id_search_node",
        END: END
    }
)

# 从澄清节点到路由节点，确保用户输入后能继续执行
workflow.add_edge("clarification_node", "route_node")

# 从作者选择节点到ID搜索节点或结束工作流
workflow.add_conditional_edges(
    "author_selection_node",
    lambda state: "id_search_node" if not state.get("need_author_selection", False) and state.get("ID") else END,
    {
        "id_search_node": "id_search_node",
        END: END
    }
)

# 添加检索后的条件流程
# 领域搜索总是到generate_response_node
workflow.add_edge("field_search_node", "generate_response_node")

# 姓名搜索需要根据不同情况决定路径：需要选择、检索失败或成功
workflow.add_conditional_edges(
    "name_search_node",
    lambda state: "author_selection_node" if state.get("need_author_selection", False) else ("clarification_node" if state.get("retrieval_failure", False) else "generate_response_node"),
    {
        "author_selection_node": "author_selection_node",
        "clarification_node": "clarification_node",
        "generate_response_node": "generate_response_node"
    }
)

workflow.add_conditional_edges(
    "id_search_node",
    lambda state: "clarification_node" if state.get("retrieval_failure", False) else "generate_response_node",
    {
        "clarification_node": "clarification_node",
        "generate_response_node": "generate_response_node"
    }
)

# 在生成回复节点后,允许分支：重新检索 / 追问澄清 / 结束
workflow.add_conditional_edges(
    "generate_response_node",
    after_response_decision,
    {
        "route_node": "route_node",
        "clarification_node": "clarification_node",
        END: END
    }
)
# 导入检查点
from langgraph.checkpoint.memory import MemorySaver

# 创建检查点实例
memory = MemorySaver()

# 编译工作流，配置检查点
app = workflow.compile(checkpointer=memory)

# 示例使用
if __name__ == "__main__":
    # 设置线程ID，用于持久化状态
    thread_id = "test-thread-1"
    config = {"configurable": {"thread_id": thread_id}}
    
    # 初始化状态
    initial_state = {
        "messages": [HumanMessage(content="我想找一个做机器学习的教授")],
        "user_query": "我想找一个做机器学习的教授",
        "route_decision": None,
        "clarification_question": None,
        "retrieved_professors": [],
        "current_step": "start",
        "need_reretrieve": False,
        "query_expansion": None,
        "original_query": None,
        "author_details": [],
        "chat_history": []
    }
    
    print("=== 开始运行工作流 ===")
    
    # 首次运行工作流
    result = app.invoke(initial_state, config=config)
    
    # 检查是否有中断
    while "__interrupt__" in result:
        print("\n=== 工作流已中断，等待用户输入 ===")
        
        # 提取中断信息
        interrupt_info = result["__interrupt__"][0].value
        print(f"中断信息: {interrupt_info}")
        
        # 模拟用户输入
        user_input = input("请输入您的回复: ")
        
        # 使用 Command 恢复执行
        from langgraph.types import Command
        result = app.invoke(Command(resume=user_input), config=config)
    
    print("\n=== 工作流执行完成 ===")
    
    # 打印最终结果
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