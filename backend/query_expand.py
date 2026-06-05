import os
from dashscope import MultiModalConversation
import dashscope
import time
from dotenv import load_dotenv
load_dotenv()
dashscope.base_http_api_url = 'https://dashscope.aliyuncs.com/api/v1'

QUERY_EXPAND_MODEL = "qwen3.6-flash-2026-04-16"


def _extract_response_text(response) -> str:
    status_code = getattr(response, "status_code", 200)
    if status_code != 200:
        code = getattr(response, "code", "")
        message = getattr(response, "message", "")
        raise RuntimeError(f"Qwen query expansion failed: status={status_code}, code={code}, message={message}")

    content = response.output.choices[0].message.content
    if isinstance(content, list):
        return "".join(item.get("text", "") for item in content if isinstance(item, dict)).strip()
    return str(content).strip()


def query_expand(query: str) -> str:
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

    3. 输出要求：
    - 150字内连贯段落，并包含3-5个精确的学术领域术语（可以输出英文术语）
    - 直接陈述研究对象的机制与关联
    - 禁用"该研究""本文"等元话语‘
    - 关键词需尽可能覆盖纵向层级，排除泛化词汇（如"分析""影响"）

    输入：{query}
    """

    response = MultiModalConversation.call(
        api_key = os.getenv("question_translate_API_KEY"),
        model=QUERY_EXPAND_MODEL,
        messages=[{'role': 'user', 'content': [{'text': advanced_prompt.format(query=query)}]}],
        enable_thinking=False,
    )
    


    # print(f"deepseek res: {res['message']['content']}")
    return _extract_response_text(response)

if __name__ == '__main__':
    query = '后训练和微调有什么区别？'
    time1 = time.time()
    print(query_expand(query))
    time2 = time.time()
    print(f'time cost: {time2 - time1}')
