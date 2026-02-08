import json
import os
from dashscope import Generation
import dashscope
import re
import torch
import time
from dotenv import load_dotenv
load_dotenv()
dashscope.base_http_api_url = 'https://dashscope.aliyuncs.com/api/v1'

#llm_explain(author_id,author_papers,0,user_call=True)
# 这里的 author_id 是一个字符串，可能是一个作者的名字，也可能是一个作者的 id
def llm_explain(query, info, rank, user_call: bool = False):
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
        response = Generation.call(
            api_key = os.getenv("result_explanation_API_KEY"),
            model="qwen3-max",
            messages=[{'role': 'user', 'content': prompt.format(query=query, info=titles)}],
            result_format="message",
            )
    return response.output.choices[0].message.content

if __name__ == '__main__':
    time1 = time.time()
    print(llm_explain('张三', [{'title': '基于深度学习的图像识别技术研究'},{'title': '卷积神经网络在自然语言处理中的应用'},{'title': '生成对抗网络及其在图像生成中的应用'}],0,user_call=True))
    time2 = time.time()
    print(f'time cost: {time2 - time1}')