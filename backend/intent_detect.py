from dotenv import load_dotenv 
load_dotenv() 
from dashscope import Generation 
import json
import os
import re
def intent_detect(message: str):
    tools = [
        { 
            "name": "field_search", 
            "description": "当用户提供明确的研究方向或技术名称的关键词时使用此工具。", 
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
            "description": "当用户提供了明确的姓名时使用此工具。", 
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "姓名，去除职务等修饰词，如'张三'、'李四'等",
                    }
                },
                "required": ["name"]
            } 
        }, 
        { 
            "name": "dialogue", 
            "description": "当用户需要与助手进行对话时使用此工具。", 
            "parameters": {}
        },
    ]     
    import json
    tools_string = json.dumps(tools,ensure_ascii=False) 
    
    system_prompt = f"""你是一个专业的意图分析助手，负责分析用户寻找学者或研究领域的需求。请分析用户输入的意图，并按以下规则分类：

    1. 如果用户明确提到了具体的学者姓名（如"张三"、"李某某老师"、"王xx教授"等），分类为 "name_search"
    2. 如果用户输入的是学工号（如"MG1436029"、"0102002"、"MF103301"、"DG0414018"等），通常为一串数字或字母加数字，分类为 "ID_search"
    3. 如果用户描述了具体的研究方向或技术名称（如"我想找机器学习领域的老师"、"生物信息学"、"鲁迅文学研究"、"姓名消歧"等）,，注意历史人物姓名文学作者姓名等不属于学者姓名应该属于研究方向或领域，分类为 "field_search"
    4. 如果用户的需求不需要进行检索，分类为"dialogue"
    可选行动：
    - ID_search: 根据学工号检索
    - field_search: 根据用户描述的研究方向或领域进行检索
    - name_search: 根据姓名检索
    - dialogue: 与助手进行对话
    The tools you can use are as follows:
    {tools_string}
    Response in INTENT_MODE."""
    messages = [ 
        {'role': 'system', 'content': system_prompt}, 
        {'role': 'user', 'content': message} 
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
    elif 'dialogue' in str(res):
        decision = 'dialogue'
    else:
        try:
            decision = res.get('tool_call')[0].get('name')
        except:
            decision = res.get('content')
    return decision, params

if __name__ == "__main__":
    import time
    message = "RAG"
    t1 = time.time()
    decision, params = intent_detect(message)
    t2 = time.time()
    print(decision, params)
    print(t2-t1)
