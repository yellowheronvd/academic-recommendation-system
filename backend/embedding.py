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


def get_embedding(text: list[str]) -> dict:
    """获取文本的嵌入向量
    
    Args:
        text: 文本列表
        
    Returns:
        dict: 文本到向量的映射
    """
    client = OpenAI(
        api_key=os.getenv("embedding_API_KEY"),  
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
    )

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


if __name__ == "__main__":
    # 测试
    text = ['风急天高猿啸哀', '渚清沙白鸟飞回']
    result = get_embedding(text)
    print("Embedding result:")
    for t, vec in result.items():
        print(f"Text: {t}")
        print(f"Vector length: {len(vec)}")
        print(f"First 5 values: {vec[:5]}")
        print()
