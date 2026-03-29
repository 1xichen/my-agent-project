import requests
import json
import os
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()
api_key = os.getenv("ZHIPU_API_KEY")
url = "https://open.bigmodel.cn/api/paas/v4/chat/completions"
headers = {
    "Content-Type": "application/json",
    "Authorization": f"Bearer {api_key}"
}

# 定义一个简单的工具函数（真实执行）
def get_current_time():
    return datetime.now().strftime("%Y年%m月%d日 %H:%M:%S")

# 工具描述（告诉模型）
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "获取当前时间",
            "parameters": {"type": "object", "properties": {}, "required": []}
        }
    }
]

messages = [{"role": "system", "content": "你是一个助手，可以调用工具获取当前时间。"}]

print("开始对话，输入 quit 退出")
while True:
    user_input = input("你: ")
    if user_input.lower() == "quit":
        break
    messages.append({"role": "user", "content": user_input})
    
    # 第一次请求，带上 tools
    data = {
        "model": "glm-4-flash",
        "messages": messages,
        "tools": tools  # 关键：告诉模型有这些工具可用
    }
    response = requests.post(url, headers=headers, json=data)
    result = response.json()
    
    # 检查模型是否需要调用工具
    choice = result["choices"][0]
    if "tool_calls" in choice["message"]:
        # 模型要求调用工具
        tool_call = choice["message"]["tool_calls"][0]
        tool_name = tool_call["function"]["name"]
        # 这里只支持 get_current_time，所以直接调用
        if tool_name == "get_current_time":
            tool_result = get_current_time()
            # 把工具结果加入对话历史
            messages.append(choice["message"])  # 添加模型的工具调用请求
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call["id"],
                "content": tool_result
            })
            # 第二次请求，让模型根据工具结果生成最终答案
            data2 = {
                "model": "glm-4-flash",
                "messages": messages
            }
            response2 = requests.post(url, headers=headers, json=data2)
            final_result = response2.json()
            reply = final_result["choices"][0]["message"]["content"]
            print("AI:", reply)
            messages.append({"role": "assistant", "content": reply})
        else:
            print("未知工具:", tool_name)
    else:
        # 模型直接回答
        reply = choice["message"]["content"]
        print("AI:", reply)
        messages.append({"role": "assistant", "content": reply})