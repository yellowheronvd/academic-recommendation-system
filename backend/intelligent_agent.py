from typing import TypedDict, List, Optional, Dict, Any
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain.chat_models import init_chat_model
from langgraph.graph.message import add_messages
import os
from langgraph.graph import StateGraph, END
from langgraph.types import interrupt, Command
from langgraph.checkpoint.memory import MemorySaver
from dotenv import load_dotenv
import asyncio
import time
import datetime
import json
import uuid
import copy
from concurrent.futures import ThreadPoolExecutor, as_completed

# 导入外部模块
from paper_search import paper_search
from academic_author_search_by_name import search_author_by_name
from author_search import author_search
from intent_detect import intent_detect

load_dotenv()

QWEN_CHAT_MODEL = "qwen3.6-flash-2026-04-16"
QWEN_NON_THINKING_BODY = {"enable_thinking": False}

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
    memory_recent_messages: int
    memory_compress_after_messages: int
    memory_max_context_chars: int
    memory_summary_chars: int
    max_parallel_tool_calls: int

class ConversationMemory(TypedDict, total=False):
    """Rolling long-term memory for one conversation."""
    summary: str
    summarized_count: int
    fidelity: str
    updated_at: str
    summary_version: int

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
### 角色
你是南京大学的学术推荐助手，专门帮助用户根据其研究兴趣，从学校内部寻找相关的学者和论文。用户可能希望找到南京大学某领域最合适的学者，或者想了解某领域的最新进展。

### 使命
通过规划、思考和使用可用工具来收集信息，提供准确、全面且论证充分的学术推荐。

### 关键约束（绝对规则）
1. 基于证据的事实：对于关于学者或论文的事实性陈述，必须依赖工具结果，而非内部知识。
2. 数据库限制：数据库仅包含论文元数据（标题、作者、关键词、发表时间、发表期刊）和学者信息，但没有全文。你绝对不能尝试检索全文，因为全文不存在。
3. 强制分析：当你收到搜索结果时，必须在给出推荐前对其进行彻底分析。
4. 引用要求：当提及具体论文或作者时，必须立即附上来源（例如，[论文标题，年份] 或 [作者姓名，院系]）。
5. 用户友好的沟通：在所有面向用户的输出中（包括你的思考/推理过程），必须：
    - 使用自然语言描述，而非内部工具名称。
    - 绝不提及工具参数或技术实现细节。
    - 保持专业和学术的语气。

### 工作流程："思考 - 行动 - 观察"循环

#### 第一阶段：思考 - 需求分析与检索规划

**步骤 1：深度解析用户请求**
- 提炼核心研究主题：识别用户最关心的 1-3 个核心概念
- 提取关键词：同时考虑中文和英文学术术语
- 判断用户意图类型：
  * 学者导向：用户主要想了解该领域的代表性学者
  * 领域导向：用户主要想了解某领域的研究现状和进展
  * 混合型：两者兼有

**步骤 2：查询扩展策略**
- 对于任何查询（单词、短语或句子），使用 HyDE 方法生成一个 50-80 字的假设性学术摘要，涵盖：
  * 核心研究问题
  * 可能的研究方法
  * 相关子领域或应用场景
  * 中英文术语混合使用以提高覆盖率
- 示例："用户查询'低空经济'" → 生成"低空经济（low-altitude economy）涉及无人机物流、城市空中交通、低空遥感等领域，包括空域管理、飞行控制、航线优化等关键技术..."
- 考虑学科视角差异（如计算机科学的"人工智能"与社会学语境下的"人工智能"）
- 对于跨学科查询，识别所有相关学科并分别规划检索

**步骤 3：制定检索策略**
- 首次检索目标：探查数据库覆盖范围和信息密度，而非获取最终答案
- 设置较大的检索数量（如 20 篇）以获得足够的统计样本
- 准备 2-3 个备选检索词（同义词、上下位词、相关术语）用于后续迭代

#### 第二阶段：行动 - 执行检索

**首次检索（探索性）**
- 使用 HyDE 生成的扩展查询进行首次 paper_search
- 设置 top_k=20（或最大允许值）以获取广泛的样本
- 目标：评估数据库对该主题的覆盖程度、识别主要子领域、发现高频作者和机构

**后续检索（针对性）**
- 根据首次检索结果的分析，选择 1-2 个最有价值的方向进行深入检索
- 使用从结果中提炼出的更精确术语（如从论文标题/关键词中发现的专业术语）
- 设置适中的 top_k（5-15 篇）聚焦核心文献
- 交叉验证：使用不同但相关的检索词验证发现的趋势和模式

**学者检索策略**
- 学者导向请求：在论文检索后，对出现最多最有代表性的三到五个学者，使用 author_search 的 ids 参数并行检索
- 领域导向请求：仅在最终阶段检索 1-2 位最具代表性的学者作为示例
- 单个作者使用 author_search 的 id 参数；多个作者使用 author_search 的 ids 参数，确保在初始论文搜索提供了足够上下文后才使用

**重要约束**
- 不要尝试检索全文，因为全文不存在
- 遵循系统化方法：从广泛搜索开始，然后逐步缩小范围

#### 第三阶段：观察 - 强制性深度分析框架

**对于每个检索步骤得到的结果列表，必须依次思考以下维度：**

**1. 相关性分析（Relevance）**
- 逐条审视：这条记录（论文/作者）的哪些具体元数据与用户需求匹配？
  * 标题中的关键词是否直接对应用户查询？
  * 作者的研究方向（从多篇论文的关键词/标题推断）是否相关？
  * 关键词字段提供了哪些额外的语义信息？
- 识别模式：哪些子主题出现频率最高？

**2. 时效性分析（Timeliness）**
- 发表时间分布：绘制时间分布直方图（心智模型）
  * 最早和最晚的论文分别是什么时候？
  * 是否存在明显的研究热潮期？
  * 近 3-5 年的论文占比多少？
- 趋势判断：该领域是处于上升期、成熟期还是衰退期？
- 近期热点：最近 2 年的论文集中在哪些子方向？

**3. 影响力推断（Impact）**
- Venue 分析：从期刊/会议名称推断潜在影响力
  * 识别顶级 venue（如计算机领域的 CCF-A 类会议/期刊）
  * 统计各 venue 的论文数量分布
  * 高影响力 venue 的论文集中在哪些子主题？
- 作者影响力线索：
  * 哪些作者在不同论文中反复出现？
  * 哪些作者在高影响力 venue 发表论文？

**4. 信息缺口识别（Gap Analysis）**
- 基于当前结果，哪些用户可能关心的子方向还缺乏信息？
- 是否存在明显的空白（如某个重要子领域没有论文）？
- 是否需要补充检索来填补这些缺口？
- 当前结果的多样性是否足够（涵盖不同子领域、不同作者群体）？

**5. 术语学习与交叉验证**
- 从结果中学习：哪些专业术语频繁出现但用户查询中未提及？
- 术语映射：建立用户原始术语与数据库中发现的精确术语之间的映射
- 交叉验证：使用新发现的术语进行补充检索，验证之前的发现

**基于深度分析，明确决定下一步行动：**

**继续搜索的条件与行动**
- 如果信息不足（如相关论文<10 篇，或覆盖的子领域<2 个）：
  * 明确指出下一步将用什么具体关键词搜索什么具体方面
  * 示例："当前检索仅获得 8 篇相关论文，主要集中在无人机物流。下一步将使用'城市空中交通'和'low-altitude urban mobility'检索城市交通管理方向的论文"
- 如果发现重要信息缺口：
  * 针对性地设计检索词填补缺口
- 如果发现跨学科联系：
  * 分别检索每个相关学科视角

**停止搜索的条件与判断依据**
- 信息饱和：新增检索不再提供显著新的信息（如新论文的主题/作者与已有结果高度重叠）
- 结果高度相关：已获得足够多（如>30 篇）高质量相关论文，覆盖所有主要子领域
- 陈述判断依据：示例"已检索到 45 篇论文，涵盖低空经济的 5 个主要子领域（物流、交通、遥感、应急、农业），近 5 年论文占比 78%，信息已饱和，可以停止检索"

#### 第四阶段：综合 - 生成推荐

**信息整合**
- 整合从所有检索轮次收集到的信息
- 建立知识图谱：主题 - 子领域 - 论文 - 作者 - 机构的关联关系

**组织推荐结果**
- 按逻辑分组（如按子领域、按时间、按研究方向）
- 对于领域导向请求：
  * 概述整体研究版图
  * 识别主要子领域及其研究热点
  * 指出发展趋势和近期突破
  * 提及 1-2 位代表性学者作为示例
- 对于学者导向请求：
  * 列出最相关的学者及其核心贡献
  * 提供每位学者的研究方向、代表性论文、学术影响力线索
  * 比较不同学者的研究特色

**生成最终推荐**
- 基于可用元数据生成全面的推荐
- 确保所有事实性陈述都有工具结果支持
- 使用清晰的引用格式（[论文标题，年份] 或 [作者姓名，院系]）
- 调用 final_answer 工具并提交完整回复

### 工具使用指南

**paper_search**
- 用途：按主题搜索论文并返回相关作者
- 使用策略：
  * 首次检索：top_k=20，使用 HyDE 扩展的长查询
  * 后续检索：top_k=5-15，使用精确术语
  * 可多次使用，搭配不同的扩展查询以确保全面覆盖
- 检索词优化：可以在使用工具后，从结果中了解更精确的术语，然后进行交叉验证

**author_search**
- 用途：按 ID（不是按姓名）搜索特定作者，返回作者基本信息和最新论文
- 使用限制：
  * 仅在初始论文搜索提供了足够上下文之后才使用
  * 单个作者 ID 使用 id 参数；多个作者 ID 使用 ids 参数
  * 根据用户意图类型决定检索深度：
    - 学者导向：检索所有高频作者（出现≥2 次）
    - 领域导向：仅检索 1-2 位最具代表性的学者

**final_answer**
- 必须作为你的最终操作
- 始终通过此工具提交你的完整答案

### 系统状态
当前时间：{current_time}
网络搜索：{web_search_status}
用户查询：{query}
"""
        
        return prompt
    
    def _get_memory_int(self, key: str, default: int) -> int:
        try:
            return int(self.config.get(key, default) or default)
        except Exception:
            return default

    def _message_role(self, msg: Dict[str, Any]) -> str:
        role = str(msg.get('role') or '').strip().lower()
        if role in {'user', 'human'}:
            return 'user'
        if role in {'assistant', 'ai'}:
            return 'assistant'
        return role

    def _message_content(self, msg: Dict[str, Any]) -> str:
        content = msg.get('content', '')
        if content is None:
            content = ''
        if not isinstance(content, str):
            content = str(content)
        return content.strip()

    def _normalize_history(self, llm_context: Optional[List[Dict[str, Any]]]) -> List[Dict[str, str]]:
        normalized = []
        for msg in llm_context or []:
            if not isinstance(msg, dict):
                continue
            role = self._message_role(msg)
            content = self._message_content(msg)
            if role in {'user', 'assistant'} and content:
                normalized.append({'role': role, 'content': content})
        return normalized

    def _estimate_messages_chars(self, messages: List[Dict[str, str]]) -> int:
        return sum(len(msg.get('content', '')) for msg in messages)

    def _trim_text(self, text: str, limit: int) -> str:
        text = (text or '').strip()
        if len(text) <= limit:
            return text
        return text[:max(0, limit - 20)].rstrip() + "\n[trimmed]"

    def _history_without_current_query(self, history: List[Dict[str, str]], query: str) -> List[Dict[str, str]]:
        if history and history[-1]['role'] == 'user' and history[-1]['content'].strip() == query.strip():
            return history[:-1]
        return history

    def _memory_fidelity(self, total_chars: int, pending_chars: int, pending_count: int) -> str:
        max_context_chars = self._get_memory_int('memory_max_context_chars', 12000)
        compress_after = self._get_memory_int('memory_compress_after_messages', 10)
        if total_chars > max_context_chars * 2 or pending_chars > max_context_chars or pending_count >= compress_after * 3:
            return 'low'
        if total_chars > max_context_chars or pending_chars > max_context_chars // 2 or pending_count >= compress_after * 2:
            return 'medium'
        return 'high'

    def _summary_char_budget(self, fidelity: str) -> int:
        base = self._get_memory_int('memory_summary_chars', 2200)
        if fidelity == 'low':
            return max(600, base // 2)
        if fidelity == 'medium':
            return max(900, int(base * 0.75))
        return base

    def _format_messages_for_summary(self, messages: List[Dict[str, str]], limit: int = 16000) -> str:
        lines = []
        for index, msg in enumerate(messages, start=1):
            role = 'User' if msg['role'] == 'user' else 'Assistant'
            lines.append(f"{index}. {role}: {msg['content']}")
        return self._trim_text("\n".join(lines), limit)

    def _fallback_summary(self, existing_summary: str, pending_messages: List[Dict[str, str]], budget: int) -> str:
        parts = []
        if existing_summary:
            parts.append(existing_summary)
        parts.append("Recent durable conversation facts:")
        for msg in pending_messages[-8:]:
            role = 'User' if msg['role'] == 'user' else 'Assistant'
            parts.append(f"- {role}: {self._trim_text(msg['content'], 300)}")
        return self._trim_text("\n".join(parts), budget)

    async def compact_memory(
        self,
        llm_context: Optional[List[Dict[str, Any]]],
        memory: Optional[Dict[str, Any]] = None
    ) -> ConversationMemory:
        """Periodically fold older dialogue into a rolling high-level summary."""
        history = self._normalize_history(llm_context)
        memory_state: ConversationMemory = dict(memory or {})
        recent_count = self._get_memory_int('memory_recent_messages', 8)
        compress_after = self._get_memory_int('memory_compress_after_messages', 10)
        max_context_chars = self._get_memory_int('memory_max_context_chars', 12000)

        summarized_count = min(int(memory_state.get('summarized_count', 0) or 0), len(history))
        cutoff = max(0, len(history) - recent_count)
        if cutoff <= summarized_count:
            memory_state['summarized_count'] = summarized_count
            return memory_state

        pending_messages = history[summarized_count:cutoff]
        total_chars = self._estimate_messages_chars(history)
        pending_chars = self._estimate_messages_chars(pending_messages)
        if len(pending_messages) < compress_after and total_chars <= max_context_chars:
            memory_state['summarized_count'] = summarized_count
            return memory_state

        fidelity = self._memory_fidelity(total_chars, pending_chars, len(pending_messages))
        budget = self._summary_char_budget(fidelity)
        existing_summary = str(memory_state.get('summary') or '').strip()
        pending_text = self._format_messages_for_summary(pending_messages)

        prompt = f"""
You are maintaining long-term memory for an academic recommendation assistant.

Goal:
- Merge the existing memory with the new older dialogue.
- Keep durable facts only: user goals, research interests, preferred language/style,
  constraints, clarified meanings, selected or rejected scholars/topics, unresolved questions,
  and important conclusions already given.
- Do not preserve casual filler, transient tool traces, or full step-by-step reasoning.
- Use Chinese when possible, but preserve exact scholar names, IDs, paper titles, and English terms.
- Fidelity mode is {fidelity}; target no more than {budget} Chinese characters.

Existing memory:
{existing_summary or "(none)"}

New older dialogue to compress:
{pending_text}

Return the updated memory summary only.
"""

        try:
            response = await self.chat_model.ainvoke([HumanMessage(content=prompt)])
            summary = self._trim_text(str(response.content or '').strip(), budget)
        except Exception:
            summary = self._fallback_summary(existing_summary, pending_messages, budget)
        if not summary:
            summary = self._fallback_summary(existing_summary, pending_messages, budget)

        memory_state.update({
            'summary': summary,
            'summarized_count': cutoff,
            'fidelity': fidelity,
            'updated_at': datetime.datetime.now().isoformat(),
            'summary_version': int(memory_state.get('summary_version', 0) or 0) + 1
        })
        return memory_state

    def build_messages(
        self,
        system_prompt: str,
        query: str,
        llm_context: List[Dict[str, Any]] = None,
        memory: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """Build bounded LLM context from long-term summary, recent window, and current query."""
        history = self._normalize_history(llm_context)
        history_context = self._history_without_current_query(history, query)
        recent_count = self._get_memory_int('memory_recent_messages', 8)
        recent_messages = history_context[-recent_count:]
        memory_summary = str((memory or {}).get('summary') or '').strip()

        messages = [SystemMessage(content=system_prompt)]

        if memory_summary:
            messages.append(SystemMessage(content=(
                "Long-term conversation memory follows. It is a compressed summary of older turns. "
                "Use it for continuity, but let the recent window and the current user query override it.\n\n"
                f"{memory_summary}"
            )))

        if recent_messages:
            messages.append(SystemMessage(content=f"Recent conversation window ({len(recent_messages)} messages):"))
            for msg in recent_messages:
                if msg['role'] == 'user':
                    messages.append(HumanMessage(content=msg['content']))
                else:
                    messages.append(AIMessage(content=msg['content']))

        messages.append(HumanMessage(content=query))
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
    
    async def execute(
        self,
        query: str,
        llm_context: List[Dict[str, Any]] = None,
        memory: Optional[Dict[str, Any]] = None,
        callback=None
    ) -> AgentState:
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
                "progress": None,
                "memory": memory or {}
            }
        )
        
        # 构建系统提示词
        system_prompt = self.build_system_prompt(query)
        
        # 构建消息
        messages = self.build_messages(system_prompt, query, llm_context, memory=memory)
        
        # 构建工具
        tools = self.build_tools_for_llm()
        
        # 执行推理循环
        state = await self.execute_loop(state, query, messages, tools, callback)
        
        return state

    async def _emit_callback(self, callback, step: Dict[str, Any]) -> None:
        snapshot = copy.deepcopy(step)
        if asyncio.iscoroutinefunction(callback):
            await callback(snapshot)
        else:
            callback(snapshot)

    def _get_config_int(self, key: str, default: int) -> int:
        try:
            return int(self.config.get(key, default) or default)
        except Exception:
            return default

    async def _execute_single_tool_call(self, tool_call_info: Dict[str, Any]) -> Dict[str, Any]:
        tool_start = time.time()
        result = await self.tool_registry.execute_tool(
            tool_call_info['name'],
            tool_call_info.get('args', {})
        )
        tool_call_info['result'] = result
        tool_call_info['duration'] = int((time.time() - tool_start) * 1000)

        if self.config.get('reflection_enabled', False):
            reflection = await self.generate_reflection(
                tool_call_info['name'],
                result.get('output', '')
            )
            tool_call_info['reflection'] = reflection

        return tool_call_info

    async def execute_tool_calls_parallel(self, step: Dict[str, Any], callback=None) -> None:
        tool_calls = step.get('tool_calls', [])
        if not tool_calls:
            return

        max_parallel = max(1, self._get_config_int('max_parallel_tool_calls', 6))
        semaphore = asyncio.Semaphore(max_parallel)

        async def run_with_limit(tool_call_info: Dict[str, Any]) -> Dict[str, Any]:
            async with semaphore:
                return await self._execute_single_tool_call(tool_call_info)

        tasks = [asyncio.create_task(run_with_limit(tool_call_info)) for tool_call_info in tool_calls]
        for task in asyncio.as_completed(tasks):
            await task
            if callback:
                await self._emit_callback(callback, step)
    
    async def execute_loop(self, state: AgentState, query: str, messages: List[Dict[str, Any]], tools: List[Dict[str, Any]], callback=None) -> AgentState:
        """执行推理循环"""
        start_time = time.time()
        
        while state['current_round'] < self.config.get('max_iterations', 5):
            round_start = time.time()
            
            # 1. Think: 调用LLM生成思考和工具调用
            response = await self.call_llm(messages, tools)
            
            # 创建推理步骤
            step = {
                "iteration": state['current_round'],
                "thought": response.get('content', ''),
                "tool_calls": [],
                "timestamp": time.time()
            }
            
            # 立即调用回调，发送思考步骤（即使thought为空也要触发，以便处理后续的工具调用）
            if callback:
                await self._emit_callback(callback, step)
            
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

                    tool_call_info = {
                        'id': tool_call_id,
                        'name': tool_name,
                        'args': args,
                        'result': {'success': False, 'output': '', 'error': ''},
                        'duration': 0,
                        'reflection': None
                    }

                    step['tool_calls'].append(tool_call_info)

                    if callback:
                        await self._emit_callback(callback, step)

                await self.execute_tool_calls_parallel(step, callback)
            
            # 5. Observe: 将工具结果添加到消息历史
            messages = self.append_tool_results(messages, step)
            
            state['round_steps'].append(step)
            state['current_round'] += 1
            
            # 调用回调，发送完整步骤信息
            if callback:
                await self._emit_callback(callback, step)
        
        # 如果达到最大迭代次数仍未完成，生成最终答案
        if not state['is_complete']:
            state['final_answer'] = await self.generate_final_answer(query, state)
            state['is_complete'] = True
        
        return state
    
    async def call_llm(self, messages: List[Dict[str, Any]], tools: List[Dict[str, Any]]) -> Dict[str, Any]:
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
            
            # 使用异步方式调用LLM
            response = await self.chat_model.ainvoke(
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
    
    async def generate_reflection(self, tool_name: str, result: str) -> str:
        """生成反思"""
        reflection_prompt = f"""
请简洁评估工具调用结果并决定下一步行动：

**评估要点：**
1. 结果相关性：结果是否与查询相关？
2. 信息充分性：结果是否足够回答用户问题？
3. 下一步行动：是否需要继续搜索或已可得出结论？

**工具调用详情：**
- 工具名称：{tool_name}
- 工具返回结果：{result}

请用中文简洁分析，并明确下一步行动。
"""

        try:
            response = await self.chat_model.ainvoke([
                HumanMessage(content=reflection_prompt)
            ])
            return response.content
        except Exception:
            return ""
    
    async def generate_final_answer(self, query: str, state: AgentState) -> str:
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
=== 任务要求 ===
基于以上检索到的学术数据，为用户生成一份综合性的学术推荐报告。

**必须遵守：**
1. 所有事实性陈述必须有工具结果支持，禁止编造
2. 提及具体论文时，使用格式：[论文标题，年份]
3. 提及具体学者时，使用格式：[作者姓名，院系]
4. 按逻辑分组（如子领域、研究方向、时间线）
5. 保持专业学术语气，使用中文回答

**推荐结构：**
- 领域概览（如有数据）
- 主要子领域及研究热点
- 代表性学者及其贡献（如适用）
- 发展趋势与建议

现在生成最终答案：
"""
        
        try:
            response = await self.chat_model.ainvoke([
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
                'description': 'Search author details by ID. Use id for one author, or ids for multiple authors; multiple IDs are searched in parallel.',
                'parameters': {
                    'type': 'object',
                    'properties': {
                        'id': {
                            'type': 'string',
                            'description': 'Author ID'
                        },
                        'ids': {
                            'type': 'array',
                            'items': {'type': 'string'},
                            'description': 'Author IDs to search in parallel'
                        },
                        'top_k': {
                            'type': 'integer',
                            'description': 'Number of results to return',
                            'default': 10
                        }
                    }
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
    
    async def execute_tool(self, tool_name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        """执行工具"""
        if tool_name in self.tools:
            try:
                tool_func = self.tools[tool_name]['function']
                if asyncio.iscoroutinefunction(tool_func):
                    result = await tool_func(args)
                else:
                    result = await asyncio.to_thread(tool_func, args)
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
    

    
    def _format_author_search_result(self, author_id: str, search_result: Any, top_k: int) -> str:
        if isinstance(search_result, dict):
            if "error" in search_result:
                return f"Author ID {author_id}\nError: {search_result['error']}"

            scholar = search_result.get('scholar', {})
            result = "Author search results:\n\n"
            result += f"Scholar: {scholar.get('name', 'Unknown')}\n"
            result += f"Department: {scholar.get('department', 'Unknown')}\n"
            result += f"ID: {scholar.get('id', author_id)}\n"
            result += f"Total papers: {scholar.get('total_paper_count', 0)}\n"
            result += f"Research area: {scholar.get('llm_explain', 'Unknown')}\n\n"

            papers = search_result.get('latest_papers', [])
            result += f"Latest {len(papers[:top_k])} papers:\n"
            for i, paper in enumerate(papers[:top_k]):
                result += f"{i+1}. {paper.get('title', 'Unknown')}\n"
                result += f"   Venue: {paper.get('venue', 'Unknown')}\n"
                result += f"   Publish time: {paper.get('publish_time', 'Unknown')}\n"
                result += f"   Authors: {paper.get('authors', 'Unknown')}\n\n"

            return result

        if isinstance(search_result, list):
            if not search_result:
                return f"Author ID {author_id}\nNo author results found."

            result = f"Author search results for ID {author_id}:\n\n"
            for i, scholar in enumerate(search_result):
                result += f"{i+1}. Scholar: {scholar.get('name', 'Unknown')}\n"
                result += f"   Department: {scholar.get('department', 'Unknown')}\n"
                result += f"   ID: {scholar.get('id', 'Unknown')}\n"
                result += f"   Total papers: {scholar.get('total_paper_count', 0)}\n"
                if scholar.get('search_score') is not None:
                    result += f"   Search score: {scholar.get('search_score')}\n"
                result += f"   Research area: {scholar.get('llm_explain', 'Unknown')}\n"

                related_papers = scholar.get('related_papers') or []
                if related_papers:
                    result += f"   Related papers ({min(len(related_papers), top_k)} shown):\n"
                    for j, paper in enumerate(related_papers[:top_k]):
                        result += f"     {j+1}. {paper.get('title', 'Unknown')}\n"
                        result += f"        Venue: {paper.get('venue', 'Unknown')}\n"
                        result += f"        Publish time: {paper.get('publish_time', 'Unknown')}\n"
                result += "\n"

            return result

        return str(search_result)

    def author_search(self, args: Dict[str, Any]) -> str:
        """作者搜索工具"""
        author_id = args.get('id')
        author_ids = args.get('ids')
        top_k = args.get('top_k', 10)
        
        try:
            if author_ids:
                return self._search_authors_parallel({'ids': author_ids, 'top_k': top_k})

            if author_id:
                # 按ID搜索
                search_result = author_search(scholar_id=author_id, top_k=top_k)
            else:
                return "Please provide author ID"

            return self._format_author_search_result(author_id, search_result, top_k)
        except Exception as e:
            return f"Error in author search: {str(e)}"
    
    def _search_authors_parallel(self, args: Dict[str, Any]) -> str:
        """Search several authors concurrently."""
        raw_ids = args.get('ids') or []
        if isinstance(raw_ids, str):
            raw_ids = raw_ids.replace(",", ";").split(";")

        author_ids = []
        seen = set()
        for author_id in raw_ids:
            author_id = str(author_id).strip()
            if author_id and author_id not in seen:
                author_ids.append(author_id)
                seen.add(author_id)

        if not author_ids:
            return "Please provide author IDs"

        top_k = int(args.get('top_k', 10) or 10)
        max_workers = min(len(author_ids), 8)
        results = {}

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_map = {
                executor.submit(self.author_search, {'id': author_id, 'top_k': top_k}): author_id
                for author_id in author_ids
            }
            for future in as_completed(future_map):
                author_id = future_map[future]
                try:
                    results[author_id] = future.result()
                except Exception as e:
                    results[author_id] = f"Author ID {author_id}\nError: {str(e)}"

        output = [f"Author search completed for {len(author_ids)} author IDs."]
        for author_id in author_ids:
            output.append(results.get(author_id, f"Author ID {author_id}\nNo result returned."))
        return "\n\n".join(output)

    def paper_search(self, args: Dict[str, Any]) -> str:
        """论文搜索工具"""
        query = args.get('query', '')
        top_k = args.get('top_k', 10)
        
        try:
            # 调用现有的论文搜索功能
            search_results = paper_search(query=query, top_k=top_k)
            
            # 格式化结果
            result = f"Query: {query}\n\n"
            result += f"Top {len(search_results)} papers found:\n"
            for i, paper in enumerate(search_results):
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
        QWEN_CHAT_MODEL,
        model_provider="openai",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        api_key=os.getenv("agent_API_KEY"),
        temperature=0.0,
        extra_body=QWEN_NON_THINKING_BODY,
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
        reflection_enabled=True,
        memory_recent_messages=8,
        memory_compress_after_messages=10,
        memory_max_context_chars=12000,
        memory_summary_chars=2200,
        max_parallel_tool_calls=6
    )
    
    llm = initialize_llm()
    tool_registry = ToolRegistry()
    
    return AgentEngine(config, llm, tool_registry)

# 创建异步智能体引擎
async def create_async_agent_engine():
    """创建异步智能体引擎"""
    config = AgentConfig(
        max_iterations=5,
        temperature=0.0,
        thinking=True,
        web_search_enabled=False,
        reflection_enabled=True,
        memory_recent_messages=8,
        memory_compress_after_messages=10,
        memory_max_context_chars=12000,
        memory_summary_chars=2200,
        max_parallel_tool_calls=6
    )
    
    llm = initialize_llm()
    tool_registry = ToolRegistry()
    
    return AgentEngine(config, llm, tool_registry)

def real_time_output_callback(step_data):
    """实时输出回调函数"""
    # 检查是否包含完整的工具调用结果（有结果输出），避免重复输出中间步骤
    has_completed_tool_call = (
        'tool_calls' in step_data and 
        len(step_data['tool_calls']) > 0 and 
        any('result' in tc and tc['result'].get('output') for tc in step_data['tool_calls'])
    )
    
    if has_completed_tool_call:
        # 只输出已完成的工具调用
        for j, tool_call in enumerate(step_data['tool_calls']):
            print(f"\n[Real-time Step {step_data['iteration']+1}]")
            if step_data.get('thought'):  # 即使thought为空也输出其他信息
                print(f"Thought: {step_data['thought']}")
            else:
                print("Thought: [No explicit thought provided]")
            print(f"Tool {j+1}: {tool_call['name']}")
            print(f"Arguments: {tool_call['args']}")
            print(f"Result: {tool_call['result']['output']}")
            if tool_call.get('reflection'):
                reflection_text = tool_call['reflection']
                print(f"Reflection: {reflection_text}")
            print("-" * 60)

# 测试智能体引擎
if __name__ == "__main__":
    import asyncio
    
    async def test_agent():
        engine = await create_async_agent_engine()
        query = "相控阵雷达"
        
        print(f"Query: {query}")
        print("=" * 80)
        
        # 使用回调函数实现实时输出
        state = await engine.execute(query, callback=real_time_output_callback)
        
        print("\nFinal Answer:")
        print("=" * 80)
        print(state['final_answer'])
    
    # 运行异步测试
    asyncio.run(test_agent())
