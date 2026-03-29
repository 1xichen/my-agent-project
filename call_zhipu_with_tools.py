# 导入必要的库
import requests
import json
import os
from datetime import datetime
from dotenv import load_dotenv

# 加载 .env 文件中的 API Key
load_dotenv()
api_key = os.getenv("ZHIPU_API_KEY")
if not api_key:
    raise ValueError("请在 .env 文件中设置 ZHIPU_API_KEY")

# 智谱 API 的地址
url = "https://open.bigmodel.cn/api/paas/v4/chat/completions"

# 请求头，包含认证信息
headers = {
    "Content-Type": "application/json",
    "Authorization": f"Bearer {api_key}"
}

# ========== 第一步：定义工具（获取当前时间） ==========
# 这个函数是真实执行的 Python 函数，返回当前时间字符串
def get_current_time():
    now = datetime.now()
    return now.strftime("%Y年%m月%d日 %H:%M:%S")

# 这个是给模型看的“工具说明书”，告诉模型这个工具叫什么、干什么、需要什么参数
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "获取当前日期和时间",
            "parameters": {
                "type": "object",
                "properties": {},   # 这个工具不需要参数
                "required": []
            }
        }
    }
]

# ========== 第二步：初始化对话历史 ==========
messages = [
    {"role": "system", "content": "你是一个助手，可以使用工具来帮助用户。当用户询问时间时，请调用 get_current_time 工具."}
]

print("开始对话，输入 quit 退出")
while True:
    user_input = input("你: ")
    if user_input.lower() == "quit":
        break

    # 把用户输入加到对话历史
    messages.append({"role": "user", "content": user_input})

    # ========== 第一次请求：发送消息 + 工具描述 ==========
    data = {
        "model": "glm-4-flash",
        "messages": messages,
        "tools": tools   # 关键：告诉模型有哪些可用工具
    }

    response = requests.post(url, headers=headers, json=data)
    result = response.json()

    # 检查响应中是否包含工具调用请求
    choice = result["choices"][0]
    message = choice["message"]

    if "tool_calls" in message and message["tool_calls"]:
        # 模型要求调用工具
        tool_call = message["tool_calls"][0]          # 只处理第一个工具调用
        tool_name = tool_call["function"]["name"]
        tool_arguments = json.loads(tool_call["function"]["arguments"])   # 解析参数（本例为空）

        # 执行对应的函数
        if tool_name == "get_current_time":
            tool_result = get_current_time()
        else:
            tool_result = "未知工具"

        # 将模型的工具调用请求添加到对话历史
        messages.append(message)

        # 将工具执行结果添加到对话历史
        messages.append({
            "role": "tool",
            "tool_call_id": tool_call["id"],
            "content": tool_result
        })

        # ========== 第二次请求：将工具结果发回模型，让它生成最终回答 ==========
        data2 = {
            "model": "glm-4-flash",
            "messages": messages
        }
        response2 = requests.post(url, headers=headers, json=data2)
        result2 = response2.json()
        final_message = result2["choices"][0]["message"]
        reply = final_message["content"]
        print("AI:", reply)

        # 将最终回答也加入对话历史（可选，便于后续继续对话）
        messages.append({"role": "assistant", "content": reply})
    else:
        # 模型直接回答，没有调用工具
        reply = message["content"]
        print("AI:", reply)
        messages.append({"role": "assistant", "content": reply})