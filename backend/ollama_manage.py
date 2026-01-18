import re
import os
import itertools
from queue import PriorityQueue, Queue
import threading
from openai import OpenAI

class OllamaManager:
    def __init__(self):
        self._task_queue = PriorityQueue()
        self._counter = itertools.count()  # 添加计数器用于解决优先级相同时的比较问题
        self._lock = threading.Lock()
        self._worker_thread = threading.Thread(target=self._gpu_worker, daemon=True)
        self._worker_thread.start()
        self.client = OpenAI(api_key="4edb67a67e50472182074dd6be95fe0fb26bcfde0247482c81992a35ac158e2a", base_url="https://ds.nju.edu.cn/api/v1")
        
    def _call_ollama(self, query):
        """ GPU 线程执行推理 """
        try:
            res = self.client.chat.completions.create(
                model="a4537573-e06a-4970-b0cf-a46c6706d41d",
                stream=False,
                messages=[{'role': 'user', 'content': query}],
            )
            return res.choices[0].message.content
        except Exception as e:
            return f"Error in API call: {str(e)}"

    def _gpu_worker(self):
        """ GPU 专用线程处理任务 """
        while True:
            try:
                # 修改这里：添加计数器作为第三个元素
                priority, count, (query, result_queue) = self._task_queue.get()
                response = self._call_ollama(query)
                result_queue.put(response)  # 任务完成后，把结果放入队列
                self._task_queue.task_done()
            except Exception as e:
                # 如果出现异常，确保将错误信息返回给调用者
                if 'result_queue' in locals():
                    result_queue.put(f"Error in worker thread: {str(e)}")

    def add_task(self, query: str, priority: int = 0):
        """ 提交任务并返回同步结果 """
        result_queue = Queue()  # 每个任务创建一个结果队列
        with self._lock:
            # 修改这里：添加计数器作为第二个元素，解决优先级相同时的比较问题
            count = next(self._counter)
            self._task_queue.put((priority, count, (query, result_queue)))

        return result_queue.get()  # 阻塞等待 GPU 线程返回结果

    
def llm_explain(query, info, rank, user_call: bool = False):
    """
    根据用户输入的研究领域和系统返回的作者信息，概括作者的主要研究领域和代表性论文
    """
    prompt = """
    请你概括作者发文涉及到的1到3个主要研究领域，分条列出，并在后面输出一篇代表性论文。
    注意：
    严格输出要求：
    - 中文自然语言
    - 禁用元话语
    - 理由分为2-3点，用数字分段标记，每点之间需要换行，以达成较好的显示效果

    系统检索到的论文：{info}
    """
    titles = ''
    for item in info:
        titles += f"Title: {item['title']}\n"
    
    if user_call:
        res = ollamaManager.add_task(prompt.format(query=query, info=titles), priority=0)
    else:
        res = ollamaManager.add_task(prompt.format(query=query, info=titles), priority=rank)
        
    return re.sub(r'.*</think>', '', res, flags=re.DOTALL)


def query_expand(query: str) -> str:
    """
    对用户的输入需求进行术语描述和适当拓展
    """
    advanced_prompt = """
    你是在线科研合作系统的学术映射引擎，请对用户的输入需求进行术语描述，可进行适当拓展。注意：

    1. 描述原则：
    - 识别输入中的非专业表述，转化为学术术语
    - 保持描述的简洁性和准确性
    - 保持描述的可理解性和可解释性

    2. 扩展原则：
    - 保持原始需求的核心语义（权重占比60%）
    - 纵向覆盖尽可能多的子研究领域
    - 避免过度拓展，聚焦查询问题本身
    - 如果输入的需求属于社科领域，则描述应涉及理论应用、方法论和实际影响，保持其专业性，不混入技术词汇；而属于技术领域则涉及算法、系统和工具，要深入技术和研究细节，避免宽泛术语。

    3. 双模输出要求：
    [自然语言部分]
    - 150字内连贯段落
    - 直接陈述研究对象的机制与关联
    - 禁用"该研究""本文"等元话语

    [JSON部分]
    - 生成"domain_related_keywords"字段
    - 包含3-5个精确的学术领域术语
    - 关键词需尽可能覆盖纵向层级
     排除泛化词汇（如"分析""影响"）
    {{
    "domain_related_keywords": ["关键词1", "关键词2", ...]
    "en_domain_related_keywords": ["key1", "key2", ...]
    }}


    请同时输出自然语言描述与标准JSON格式
    输入：{query}
    """
    output_prompt = advanced_prompt.format(query=query)
    res = ollamaManager.add_task(output_prompt, priority=1)
    
    return re.sub(r'.*</think>', '', res, flags=re.DOTALL)


# 全局实例
ollamaManager = OllamaManager()


if __name__ == '__main__':
    query = '人工智能'
    print(query_expand(query))
