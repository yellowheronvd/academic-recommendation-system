#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
embedding功能模块
"""

import os
import json
from openai import OpenAI
from dotenv import load_dotenv


load_dotenv()

# 创建单例客户端实例
client = None

def _get_client():
    """获取客户端实例（单例模式）"""
    global client
    if client is None:
        client = OpenAI(
            api_key=os.getenv("embedding_API_KEY"),  
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
        )
    return client

def close_client():
    """关闭客户端连接"""
    global client
    if client:
        # 注意：OpenAI客户端没有显式的close方法，但Python的垃圾回收会处理
        # 这里我们将其设置为None，以便释放资源
        client = None
        print("OpenAI client closed")


def get_embedding(text: list[str]) -> dict:
    """获取文本的嵌入向量
    
    Args:
        text: 文本列表
        
    Returns:
        dict: 文本到向量的映射
    """
    try:
        client = _get_client()

        completion = client.embeddings.create(
            model="text-embedding-v4",
            input=text,
            dimensions=1024,
            encoding_format="float"
        )

        embed_dict = {}
        for i in range(len(completion.data)):
            embed_dict[text[i]] = json.loads(completion.model_dump_json())['data'][i]['embedding']
        return embed_dict
    except Exception as e:
        print(f"Error in get_embedding: {e}")
        return {}


if __name__ == "__main__":
    # 测试
    text = ['风急天高猿啸哀']
    result = get_embedding(text)
    print(result)
    print("Embedding result:")
    for t, vec in result.items():
        print(f"Text: {t}")
        print(f"Vector length: {len(vec)}")
        print(f"First 5 values: {vec[:5]}")
        print()
