import requests
import json
import os
from dotenv import load_dotenv

# 加载 .env 文件中的环境变量
load_dotenv()
print("API Key:", os.getenv("ZHIPU_API_KEY"))
# 从环境变量获取 API Key
api_key = os.getenv("ZHIPU_API_KEY")
if not api_key:
    raise ValueError("请在 .env 文件中设置 ZHIPU_API_KEY")

url = "https://open.bigmodel.cn/api/paas/v4/chat/completions"

headers = {
    "Content-Type": "application/json",
    "Authorization": f"Bearer {api_key}"
}

data = {
    "model": "glm-4-flash",   # 免费且快速的模型
    "messages": [
        {"role": "user", "content": "我叫小明"},
        {"role":"assistant","content":"你好，小明！"},
        {"role":"user","content":"我叫什么名字？"},
        {"role": "assistant","content":"你叫小明。"},
        {"role":"user","content":"我最好的朋友叫什么？"},
        {"role":"assistant","content":"你最好的朋友叫小华。"}
    ]
}

response = requests.post(url, headers=headers, json=data)

# 检查请求是否成功
if response.status_code == 200:
    result = response.json()
    reply = result["choices"][0]["message"]["content"]
    print("AI 回复：", reply)
else:
    print("请求失败，状态码：", response.status_code)
    print("错误信息：", response.text)