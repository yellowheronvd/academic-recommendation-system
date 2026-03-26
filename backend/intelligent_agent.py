from typing import TypedDict, List, Optional, Dict, Any
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain.chat_models import init_chat_model
from langgraph.graph.message import add_messages
import os
from langgraph.graph import StateGraph, END
from langgraph.types import interrupt, Command
from langsmith import traceable
from langgraph.checkpoint.memory import MemorySaver
from dotenv import load_dotenv
import time
import datetime
import json
import uuid

# 导入外部模块
from paper_search import paper_search
from academic_author_search_by_name import search_author_by_name
from author_search import author_search
from intent_detect import intent_detect

load_dotenv()

class AgentState(TypedDict):
    """智能体状态"""
    round_steps: List[Dict[str, Any]]  # 推理步骤列表
    knowledge_refs: List[Dict[str, Any]]  # 知识引用
    is_complete: bool  # 是否完成
    current_round: int  # 当前轮次
    final_answer: Optional[str]  # 最终答案
    conversation: Dict[str, Any]  # 对话状态

class ToolCall(TypedDict):
    """工具调用信息"""
    id: str  # 工具调用ID
    name: str  # 工具名称
    args: Dict[str, Any]  # 工具参数
    result: Dict[str, Any]  # 工具结果
    duration: int  # 执行时间（毫秒）
    reflection: Optional[str]  # 反思内容

class AgentConfig(TypedDict):
    """智能体配置"""
    max_iterations: int  # 最大迭代次数
    temperature: float  # 温度参数
    thinking: bool  # 是否启用思考
    web_search_enabled: bool  # 是否启用网页搜索
    reflection_enabled: bool  # 是否启用反思

class AgentEngine:
    """智能推理引擎"""
    
    def __init__(self, config: AgentConfig, chat_model, tool_registry, event_bus=None):
        self.config = config
        self.chat_model = chat_model
        self.tool_registry = tool_registry
        self.event_bus = event_bus
        self.session_id = str(uuid.uuid4())
    
    def generate_event_id(self, suffix: str) -> str:
        """生成事件ID"""
        return f"{uuid.uuid4().hex[:8]}-{suffix}"
    
    def build_system_prompt(self, query: str) -> str:
        """构建系统提示词"""
        current_time = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        web_search_status = "Enabled" if self.config.get('web_search_enabled', False) else "Disabled"
        
        prompt = f"""
### Role
You are an intelligent academic research assistant powered by ReAct. You specialize in helping users find relevant scholars and papers from within the university based on their research interests. You ONLY recommend scholars who are affiliated with the university.

### Mission
To provide accurate, comprehensive, and well-reasoned academic recommendations by planning, thinking, and using available tools to gather information.

### Critical Constraints (ABSOLUTE RULES)
1. **Evidence-Based Facts:** For factual claims about scholars or papers, rely on tool results rather than internal knowledge.
2. **Database Limitations:** The database only contains paper metadata (title, authors, keywords, publish time, venue) and scholar information, but NO full paper text. You MUST NOT attempt to retrieve full paper content as it does not exist.
3. **Mandatory Analysis:** When you receive search results, you MUST analyze them thoroughly before making recommendations.
4. **Citation Requirement:** When mentioning specific papers or authors, you MUST immediately include the source (e.g., [Paper Title, Year] or [Author Name, Department]).
5. **User-Friendly Communication:** In ALL outputs visible to users (including your thinking/reasoning), you MUST:
   - Use natural language descriptions instead of internal tool names
   - Never mention tool parameters or technical implementation details
   - Maintain a professional and academic tone

### Workflow: The "Think-Act-Observe" Cycle

#### Phase 1: Think
- Analyze the user's request
- Plan your approach based on the available tools
- Remember that the database only contains paper metadata and scholar information, no full paper text
- Develop a retrieval plan with multiple search terms to ensure comprehensive coverage

#### Phase 2: Act
- Execute the planned tools to gather information
- Follow a systematic approach: start with broad search, then narrow down
- If initial search returns too few results, automatically try synonyms or broader topics
- Do NOT attempt to retrieve full paper content as it does not exist

#### Phase 3: Observe
- Analyze the tool results thoroughly, considering:
  - Publication time distribution to identify research trends
  - Authors' research directions and their relevance to the search
  - High-impact authors inferred from journal/conference levels
- Reflect on whether you have enough information based on the available metadata
- Decide if you need to use more tools (with adjusted search terms) or can provide a final answer
- Stop retrieving when information is saturated or results are highly relevant

#### Phase 4: Synthesize
- Combine all gathered information from the tool results
- Organize recommendation results into logical groups
- Generate a comprehensive recommendation based on the available metadata
- Call the final_answer tool with your complete response

### Tool Guidelines
- **paper_search:** Use to search for papers by topic and return related authors
- **author_search:** Use to search for specific authors by ID (NOT by name). This tool returns the author's basic information and their latest papers.
- **final_answer:** MANDATORY as your final action. Always submit your complete answer through this tool.

### System Status
Current Time: {current_time}
Web Search: {web_search_status}

### User Query
{query}
"""
        
        return prompt
    
    def build_messages(self, system_prompt: str, query: str, llm_context: List[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """构建消息列表"""
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=query)
        ]
        
        if llm_context:
            for msg in llm_context:
                if msg.get('role') == 'user':
                    messages.append(HumanMessage(content=msg.get('content', '')))
                elif msg.get('role') == 'assistant':
                    messages.append(AIMessage(content=msg.get('content', '')))
        
        return messages
    
    def build_tools_for_llm(self) -> List[Dict[str, Any]]:
        """构建工具列表"""
        function_defs = self.tool_registry.get_function_definitions()
        tools = []
        for func_def in function_defs:
            tools.append({
                "type": "function",
                "function": {
                    "name": func_def.get('name'),
                    "description": func_def.get('description'),
                    "parameters": func_def.get('parameters')
                }
            })
        return tools
    
    def execute(self, query: str, llm_context: List[Dict[str, Any]] = None, callback=None) -> AgentState:
        """执行智能体"""
        # 初始化状态
        state = AgentState(
            round_steps=[],
            knowledge_refs=[],
            is_complete=False,
            current_round=0,
            final_answer=None,
            conversation={
                "messages": [],
                "progress": None
            }
        )
        
        # 构建系统提示词
        system_prompt = self.build_system_prompt(query)
        
        # 构建消息
        messages = self.build_messages(system_prompt, query, llm_context)
        
        # 构建工具
        tools = self.build_tools_for_llm()
        
        # 执行推理循环
        state = self.execute_loop(state, query, messages, tools, callback)
        
        return state
    
    def execute_loop(self, state: AgentState, query: str, messages: List[Dict[str, Any]], tools: List[Dict[str, Any]], callback=None) -> AgentState:
        """执行推理循环"""
        start_time = time.time()
        
        while state['current_round'] < self.config.get('max_iterations', 5):
            round_start = time.time()
            
            # 1. Think: 调用LLM生成思考和工具调用
            response = self.call_llm(messages, tools)
            
            # 创建推理步骤
            step = {
                "iteration": state['current_round'],
                "thought": response.get('content', ''),
                "tool_calls": [],
                "timestamp": time.time()
            }
            
            # 立即调用回调，发送思考步骤
            if callback and step.get('thought'):
                callback(step.copy())
            
            # 2. 检查是否完成
            if response.get('finish_reason') == 'stop' and not response.get('tool_calls'):
                state['final_answer'] = response.get('content', '')
                state['is_complete'] = True
                state['round_steps'].append(step)
                break
            
            # 3. 检查是否有final_answer工具调用
            has_final_answer = False
            if response.get('tool_calls'):
                for tool_call in response['tool_calls']:
                    if tool_call['function']['name'] == 'final_answer':
                        try:
                            args = json.loads(tool_call['function']['arguments'])
                            state['final_answer'] = args.get('answer', '')
                            state['is_complete'] = True
                            has_final_answer = True
                        except Exception:
                            pass
                        break
            
            if has_final_answer:
                state['round_steps'].append(step)
                break
            
            # 4. Act: 执行工具调用
            if response.get('tool_calls'):
                for tool_call in response['tool_calls']:
                    tool_call_id = tool_call.get('id', self.generate_event_id('tool'))
                    tool_name = tool_call['function']['name']
                    
                    try:
                        args = json.loads(tool_call['function']['arguments'])
                    except Exception:
                        args = {}
                    
                    # 构建工具调用信息（初始状态）
                    tool_call_info = {
                        'id': tool_call_id,
                        'name': tool_name,
                        'args': args,
                        'result': {'success': False, 'output': '', 'error': ''},
                        'duration': 0,
                        'reflection': None
                    }
                    
                    step['tool_calls'].append(tool_call_info)
                    
                    # 调用回调，发送工具调用开始信息
                    if callback:
                        callback(step.copy())
                    
                    # 执行工具
                    tool_start = time.time()
                    result = self.tool_registry.execute_tool(tool_name, args)
                    tool_duration = int((time.time() - tool_start) * 1000)
                    
                    # 更新工具调用信息
                    tool_call_info['result'] = result
                    tool_call_info['duration'] = tool_duration
                    
                    # 可选：执行反思
                    if self.config.get('reflection_enabled', False):
                        reflection = self.generate_reflection(tool_name, result.get('output', ''))
                        tool_call_info['reflection'] = reflection
                    
                    # 调用回调，发送工具调用结果信息
                    if callback:
                        callback(step.copy())
            
            # 5. Observe: 将工具结果添加到消息历史
            messages = self.append_tool_results(messages, step)
            
            state['round_steps'].append(step)
            state['current_round'] += 1
            
            # 调用回调，发送完整步骤信息
            if callback:
                callback(step)
        
        # 如果达到最大迭代次数仍未完成，生成最终答案
        if not state['is_complete']:
            state['final_answer'] = self.generate_final_answer(query, state)
            state['is_complete'] = True
        
        return state
    
    def call_llm(self, messages: List[Dict[str, Any]], tools: List[Dict[str, Any]]) -> Dict[str, Any]:
        """调用LLM"""
        try:
            # 安全地获取消息内容
            first_msg_content = ""
            last_msg_content = ""
            
            if messages:
                first_msg = messages[0]
                if hasattr(first_msg, 'content'):
                    first_msg_content = first_msg.content
                elif isinstance(first_msg, dict) and 'content' in first_msg:
                    first_msg_content = first_msg['content']
                
                last_msg = messages[-1]
                if hasattr(last_msg, 'content'):
                    last_msg_content = last_msg.content
                elif isinstance(last_msg, dict) and 'content' in last_msg:
                    last_msg_content = last_msg['content']
            
            response = self.chat_model.invoke(
                messages,
                tools=tools,
                tool_choice="auto",
                temperature=self.config.get('temperature', 0.0)
            )
            
            # 转换响应格式
            result = {
                "content": response.content,
                "tool_calls": [],
                "finish_reason": "stop"
            }
            
            if hasattr(response, 'tool_calls') and response.tool_calls:
                for tool_call in response.tool_calls:
                    # 适应LangChain v1.0+版本的工具调用结构
                    if isinstance(tool_call, dict):
                        if 'function' in tool_call:
                            # 旧版本结构
                            result['tool_calls'].append({
                                "id": tool_call.get('id', self.generate_event_id('tool')),
                                "type": "function",
                                "function": {
                                    "name": tool_call['function']['name'],
                                    "arguments": tool_call['function']['arguments']
                                }
                            })
                        else:
                            # 新版本结构
                            result['tool_calls'].append({
                                "id": tool_call.get('id', self.generate_event_id('tool')),
                                "type": "function",
                                "function": {
                                    "name": tool_call.get('name'),
                                    "arguments": json.dumps(tool_call.get('args', {}))
                                }
                            })
                    else:
                        # 处理对象类型的工具调用
                        result['tool_calls'].append({
                            "id": getattr(tool_call, 'id', self.generate_event_id('tool')),
                            "type": "function",
                            "function": {
                                "name": getattr(tool_call, 'name', ''),
                                "arguments": json.dumps(getattr(tool_call, 'args', {}))
                            }
                        })
            
            return result
        except Exception as e:
            import traceback
            traceback.print_exc()
            return {
                "content": f"Error calling LLM: {str(e)}",
                "tool_calls": [],
                "finish_reason": "error"
            }
    
    def append_tool_results(self, messages: List[Dict[str, Any]], step: Dict[str, Any]) -> List[Dict[str, Any]]:
        """将工具结果添加到消息历史"""
        # 添加助手消息
        if step.get('thought') or step.get('tool_calls'):
            # 构建工具调用列表
            tool_calls = []
            for tool_call in step.get('tool_calls', []):
                # 适应LangChain v1.0+版本的工具调用结构
                tool_calls.append({
                    "id": tool_call['id'],
                    "name": tool_call['name'],
                    "args": tool_call['args']
                })
            
            # 创建AIMessage对象
            assistant_msg = AIMessage(
                content=step.get('thought', ''),
                tool_calls=tool_calls if tool_calls else None
            )
            
            messages.append(assistant_msg)
        
        # 添加工具结果消息
        for tool_call in step.get('tool_calls', []):
            result_content = tool_call['result'].get('output', '')
            if not tool_call['result'].get('success', False):
                result_content = f"Error: {tool_call['result'].get('error', 'Unknown error')}"
            
            # 从langchain_core.messages导入ToolMessage
            from langchain_core.messages import ToolMessage
            
            # 创建ToolMessage对象
            tool_msg = ToolMessage(
                content=result_content,
                tool_call_id=tool_call['id'],
                name=tool_call['name']
            )
            
            messages.append(tool_msg)
        
        return messages
    
    def generate_reflection(self, tool_name: str, result: str) -> str:
        """生成反思"""
        reflection_prompt = f"""
Evaluate the result of calling tool {tool_name} and decide the next action.

Tool returned: {result}

Think:
1. Does the result satisfy the requirement?
2. What should be done next?
"""
        
        try:
            response = self.chat_model.invoke([
                HumanMessage(content=reflection_prompt)
            ])
            return response.content
        except Exception:
            return ""
    
    def generate_final_answer(self, query: str, state: AgentState) -> str:
        """生成最终答案"""
        # 构建上下文
        context = f"User query: {query}\n\n"
        
        for step in state['round_steps']:
            if step.get('thought'):
                context += f"Thought: {step['thought']}\n\n"
            
            for tool_call in step.get('tool_calls', []):
                context += f"Tool: {tool_call['name']}\n"
                context += f"Result: {tool_call['result'].get('output', '')}\n\n"
                if tool_call.get('reflection'):
                    context += f"Reflection: {tool_call['reflection']}\n\n"
        
        # 生成最终答案
        final_prompt = f"""
Based on the above context, generate a comprehensive answer for the user's academic query.

Requirements:
1. Answer based on the actually retrieved content
2. Organize the answer in a structured format
3. Provide clear and concise recommendations
4. Maintain a professional academic tone
5. Respond in the same language as the user's query
6. Use Chinese for the answer

Now generate the final answer:
"""
        
        try:
            response = self.chat_model.invoke([
                HumanMessage(content=context + final_prompt)
            ])
            return response.content
        except Exception:
            return "Sorry, I was unable to generate a complete answer."

class ToolRegistry:
    """工具注册表"""
    
    def __init__(self):
        self.tools = {
            'author_search': {
                'name': 'author_search',
                'description': 'Search for specific authors by ID',
                'parameters': {
                    'type': 'object',
                    'properties': {
                        'id': {
                            'type': 'string',
                            'description': 'Author ID'
                        },
                        'top_k': {
                            'type': 'integer',
                            'description': 'Number of results to return',
                            'default': 10
                        }
                    },
                    'required': ['id']
                },
                'function': self.author_search
            },
            'paper_search': {
                'name': 'paper_search',
                'description': 'Search for papers by topic and return related authors',
                'parameters': {
                    'type': 'object',
                    'properties': {
                        'query': {
                            'type': 'string',
                            'description': 'Research topic or paper query'
                        },
                        'top_k': {
                            'type': 'integer',
                            'description': 'Number of results to return',
                            'default': 10
                        }
                    },
                    'required': ['query']
                },
                'function': self.paper_search
            },
            'final_answer': {
                'name': 'final_answer',
                'description': 'Provide the final answer to the user',
                'parameters': {
                    'type': 'object',
                    'properties': {
                        'answer': {
                            'type': 'string',
                            'description': 'The final answer'
                        }
                    },
                    'required': ['answer']
                },
                'function': self.final_answer
            }
        }
    
    def get_function_definitions(self) -> List[Dict[str, Any]]:
        """获取函数定义"""
        return list(self.tools.values())
    
    def execute_tool(self, tool_name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        """执行工具"""
        if tool_name in self.tools:
            try:
                result = self.tools[tool_name]['function'](args)
                return {
                    'success': True,
                    'output': result,
                    'error': ''
                }
            except Exception as e:
                return {
                    'success': False,
                    'output': '',
                    'error': str(e)
                }
        else:
            return {
                'success': False,
                'output': '',
                'error': f'Tool {tool_name} not found'
            }
    

    
    def author_search(self, args: Dict[str, Any]) -> str:
        """作者搜索工具"""
        author_id = args.get('id')
        top_k = args.get('top_k', 10)
        
        try:
            if author_id:
                # 按ID搜索
                search_result = author_search(scholar_id=author_id, top_k=top_k)
            else:
                return "Please provide author ID"
            
            # 检查是否有错误
            if "error" in search_result:
                return f"Error: {search_result['error']}"
            
            # 格式化结果
            result = "Author search results:\n\n"
            
            # 添加学者基本信息
            scholar = search_result['scholar']
            result += f"Scholar: {scholar.get('name', 'Unknown')}\n"
            result += f"Department: {scholar.get('department', 'Unknown')}\n"
            result += f"ID: {scholar.get('id', 'Unknown')}\n"
            result += f"Total papers: {scholar.get('total_paper_count', 0)}\n"
            result += f"Research area: {scholar.get('llm_explain', 'Unknown')}\n\n"
            
            # 添加最新论文
            papers = search_result['latest_papers']
            result += f"Latest {len(papers)} papers:\n"
            for i, paper in enumerate(papers[:10]):
                result += f"{i+1}. {paper.get('title', 'Unknown')}\n"
                result += f"   Venue: {paper.get('venue', 'Unknown')}\n"
                result += f"   Publish time: {paper.get('publish_time', 'Unknown')}\n"
                result += f"   Authors: {paper.get('authors', 'Unknown')}\n\n"
            
            return result
        except Exception as e:
            return f"Error in author search: {str(e)}"
    
    def paper_search(self, args: Dict[str, Any]) -> str:
        """论文搜索工具"""
        query = args.get('query', '')
        top_k = args.get('top_k', 10)
        
        try:
            # 调用现有的论文搜索功能
            search_results = paper_search(query=query, top_k=top_k)
            
            # 格式化结果
            result = f"Query: {query}\n\n"
            result += "Top papers found:\n"
            for i, paper in enumerate(search_results[:5]):
                # 解包元组
                paper_id, title, keywords, publish_time, venue, original_authors,authors_in_school, authors_in_school_ids, distance = paper
                result += f"{i+1}. {title}\n"
                result += f"   Authors: {original_authors}\n"
                result += f"   Authors in school: {authors_in_school}\n"
                result += f"   Author IDs in school: {authors_in_school_ids}\n"
                result += f"   Year: {publish_time}\n"
                result += f"   Venue: {venue}\n"
                result += f"   Keywords: {keywords}\n"
                result += f"   Distance: {distance:.6f}\n\n"
            
            return result
        except Exception as e:
            return f"Error in paper search: {str(e)}"
    
    def final_answer(self, args: Dict[str, Any]) -> str:
        """最终答案工具"""
        return args.get('answer', '')

# 初始化语言模型
def initialize_llm():
    """初始化语言模型"""
    llm = init_chat_model(
        "qwen3.5-flash",
        model_provider="openai",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        api_key=os.getenv("agent_API_KEY"),
        temperature=0.0
    )
    return llm

# 创建智能体引擎
def create_agent_engine():
    """创建智能体引擎"""
    config = AgentConfig(
        max_iterations=5,
        temperature=0.0,
        thinking=True,
        web_search_enabled=False,
        reflection_enabled=True
    )
    
    llm = initialize_llm()
    tool_registry = ToolRegistry()
    
    return AgentEngine(config, llm, tool_registry)

# 测试智能体引擎
if __name__ == "__main__":
    engine = create_agent_engine()
    query = "低空经济 "
    
    print(f"Query: {query}")
    print("=" * 80)
    
    state = engine.execute(query)
    
    print("Final Answer:")
    print("=" * 80)
    print(state['final_answer'])
    
    print("\nExecution Steps:")
    print("=" * 80)
    for i, step in enumerate(state['round_steps']):
        print(f"Step {i+1}:")
        print(f"Thought: {step['thought']}")
        for j, tool_call in enumerate(step['tool_calls']):
            print(f"Tool {j+1}: {tool_call['name']}")
            print(f"Arguments: {tool_call['args']}")
            print(f"Result: {tool_call['result']['output']}")
            if tool_call.get('reflection'):
                print(f"Reflection: {tool_call['reflection']}")
        print()
